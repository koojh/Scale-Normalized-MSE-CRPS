import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request


UCI_REPO = "yaringal/DropoutUncertaintyExps"
UCI_COMMIT = "6eb4497628d12b0f300f4b4f6bdc386bebad565c"
UCI_RAW = "https://raw.githubusercontent.com/{repo}/{commit}/UCI_Datasets/{folder}/data/{fname}"

ETT_REPO = "zhouhaoyi/ETDataset"
ETT_COMMIT = "1d16c8f4f943005d613b5bc962e9eeb06058cf07"
ETT_URL = "https://raw.githubusercontent.com/{repo}/{commit}/ETT-small/ETTh1.csv".format(
    repo=ETT_REPO, commit=ETT_COMMIT
)

UCI_DATASETS = {
    "boston": "bostonHousing",
    "concrete": "concrete",
    "energy": "energy",
    "kin8nm": "kin8nm",
    "naval": "naval-propulsion-plant",
    "power": "power-plant",
    "protein": "protein-tertiary-structure",
    "wine": "wine-quality-red",
    "yacht": "yacht",
}

UCI_REQUIRED = ["data.txt", "index_features.txt", "index_target.txt"]
UCI_OPTIONAL = ["n_splits.txt", "n_epochs.txt", "n_hidden.txt", "dropout_rates.txt", "tau_values.txt"]
DEFAULT_SPLITS = {"protein": 5}
DEFAULT_SPLITS_FALLBACK = 20

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DEFAULT_OUT = os.path.join(HERE, "data_cache")
USER_AGENT = "prepare_data.py (BNN hybrid loss project)"


def sha256_of(path, chunk=1 << 20):

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def download(url, dest, force=False, optional=False, retries=4):

    if os.path.exists(dest) and not force:
        return True
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
                while True:
                    block = resp.read(1 << 20)
                    if not block:
                        break
                    out.write(block)
            os.replace(part, dest)
            return True
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code == 404 and optional:
                return False
            if e.code == 404:
                break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last_err = e
        time.sleep(2 * attempt)
    if os.path.exists(part):
        os.remove(part)
    raise RuntimeError(f"Download failed: {url} ({last_err})")


def read_int_tokens(path):
    with open(path, "r", encoding="utf-8") as f:
        return [int(float(tok)) for tok in f.read().split()]


def sanity_check_uci(ds_dir, n_splits):

    data_path = os.path.join(ds_dir, "data.txt")
    n_rows, n_cols = 0, None
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            cols = len(line.split())
            if n_cols is None:
                n_cols = cols
            elif cols != n_cols:
                raise ValueError(f"{data_path}: inconsistent column count at row {n_rows + 1}")
            n_rows += 1

    feats = read_int_tokens(os.path.join(ds_dir, "index_features.txt"))
    target = read_int_tokens(os.path.join(ds_dir, "index_target.txt"))
    if len(target) != 1:
        raise ValueError(f"{ds_dir}: expected exactly one target column")
    if max(feats + target) >= n_cols or min(feats + target) < 0:
        raise ValueError(f"{ds_dir}: feature/target index out of range")

    for k in range(n_splits):
        tr = read_int_tokens(os.path.join(ds_dir, f"index_train_{k}.txt"))
        te = read_int_tokens(os.path.join(ds_dir, f"index_test_{k}.txt"))
        if set(tr) & set(te):
            raise ValueError(f"{ds_dir}: split {k} has overlapping train/test indices")
        if len(tr) + len(te) != n_rows:
            raise ValueError(f"{ds_dir}: split {k} does not cover all {n_rows} rows ({len(tr)}+{len(te)})")

    return {"n_rows": n_rows, "n_cols": n_cols, "n_features": len(feats), "n_splits": n_splits}


def sanity_check_ett(path):
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        n_rows = sum(1 for line in f if line.strip())
    expected = ["date", "HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
    if header != expected:
        raise ValueError(f"ETTh1.csv: unexpected header {header}")
    if n_rows != 17420:
        print(f"[WARN] ETTh1.csv has {n_rows} rows (expected 17420)")
    return {"n_rows": n_rows, "columns": header}


def compute_toy_content_hash_subprocess(filepath):

    cmd = [
        sys.executable,
        "-c",
        f"import BNN_toy_generator as g; print(g.compute_toy_content_hash(r'{filepath}'))",
    ]
    try:
        out = subprocess.check_output(cmd, cwd=HERE, stderr=subprocess.DEVNULL).decode().strip()
        return out
    except Exception as e:
        print(f"[WARN] Could not compute content hash for {filepath}: {e}")
        return ""


def prepare_uci(out_dir, force, files, meta):
    print("\n--- Preparing UCI Datasets ---")
    for name, folder in UCI_DATASETS.items():
        ds_dir = os.path.join(out_dir, "uci", name)
        print(f"[UCI] {name:<9} <- {folder}")

        def url_of(fname):
            return UCI_RAW.format(repo=UCI_REPO, commit=UCI_COMMIT, folder=folder, fname=fname)

        has_n_splits = download(url_of("n_splits.txt"), os.path.join(ds_dir, "n_splits.txt"),
                                force=force, optional=True)
        if has_n_splits:
            n_splits = read_int_tokens(os.path.join(ds_dir, "n_splits.txt"))[0]
        else:
            n_splits = DEFAULT_SPLITS.get(name, DEFAULT_SPLITS_FALLBACK)

        wanted = list(UCI_REQUIRED)
        for k in range(n_splits):
            wanted += [f"index_train_{k}.txt", f"index_test_{k}.txt"]
        for fname in wanted:
            download(url_of(fname), os.path.join(ds_dir, fname), force=force)
            files[f"uci/{name}/{fname}"] = {"url": url_of(fname)}
        if has_n_splits:
            files[f"uci/{name}/n_splits.txt"] = {"url": url_of("n_splits.txt")}
        for fname in UCI_OPTIONAL:
            if fname == "n_splits.txt":
                continue
            if download(url_of(fname), os.path.join(ds_dir, fname), force=force, optional=True):
                files[f"uci/{name}/{fname}"] = {"url": url_of(fname)}

        meta[f"uci/{name}"] = sanity_check_uci(ds_dir, n_splits)
        m = meta[f"uci/{name}"]
        print(f"      rows={m['n_rows']} cols={m['n_cols']} features={m['n_features']} splits={m['n_splits']}")


def prepare_ett(out_dir, force, files, meta):
    print("\n--- Preparing ETTh1 Dataset ---")
    ett_path = os.path.join(out_dir, "ett", "ETTh1.csv")
    download(ETT_URL, ett_path, force=force)
    files["ett/ETTh1.csv"] = {"url": ETT_URL}
    meta["ett/ETTh1"] = sanity_check_ett(ett_path)
    print(f"      rows={meta['ett/ETTh1']['n_rows']}")


def prepare_toy(out_dir, force, files, meta):
    print("\n--- Preparing Synthetic Toy Datasets ---")
    toy_dir = os.path.join(out_dir, "toy")
    os.makedirs(toy_dir, exist_ok=True)


    cmd = [sys.executable, os.path.join(HERE, "BNN_toy_generator.py"), toy_dir]
    res = subprocess.run(cmd, cwd=HERE)
    if res.returncode != 0:
        raise RuntimeError("BNN_toy_generator.py failed.")

    toy_files = sorted(f for f in os.listdir(toy_dir) if f.startswith("Stage") and f.endswith(".xlsx"))
    meta["toy"] = {"file_count": len(toy_files), "files": toy_files}

    for f in toy_files:
        full_path = os.path.join(toy_dir, f)
        c_hash = compute_toy_content_hash_subprocess(full_path)
        files[f"toy/{f}"] = {
            "generator": "BNN_toy_generator.py",
            "content_sha256": c_hash,
        }
    print(f"      generated {len(toy_files)} files in {toy_dir}")


def prepare(out_dir, force=False, do_toy=True, do_uci=True, do_ett=True):

    manifest_path = os.path.join(out_dir, "MANIFEST.json")
    manifest = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "sources": {
            "uci": {"repo": "https://github.com/" + UCI_REPO, "commit": UCI_COMMIT, "protocol": "Hernandez-Lobato & Adams (2015), official splits"},
            "ett": {"repo": "https://github.com/" + ETT_REPO, "commit": ETT_COMMIT},
            "toy": {"generator": "BNN_toy_generator.py", "stages": [1, 2, 3], "scenarios": ["Gaussian_Clean", "Gaussian_Outliers", "MixedNoise", "Truncated"]},
        },
        "meta": {},
        "files": {},
    }
    if os.path.exists(manifest_path) and not force:
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                old_m = json.load(f)
                manifest["meta"] = old_m.get("meta", {})
                manifest["files"] = old_m.get("files", {})
        except Exception:
            pass

    files_info = {}
    if do_uci:
        prepare_uci(out_dir, force, files_info, manifest["meta"])
    if do_ett:
        prepare_ett(out_dir, force, files_info, manifest["meta"])
    if do_toy:
        prepare_toy(out_dir, force, files_info, manifest["meta"])

    for rel, info in sorted(files_info.items()):
        path = os.path.join(out_dir, *rel.split("/"))
        entry = {}
        if "content_sha256" in info:
            entry["content_sha256"] = info["content_sha256"]
            if "generator" in info:
                entry["generator"] = info["generator"]
        else:
            entry["bytes"] = os.path.getsize(path)
            entry["sha256"] = sha256_of(path)
            if "url" in info:
                entry["url"] = info["url"]
        manifest["files"][rel] = entry

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")

    print(f"\n[OK] {len(manifest['files'])} files cached and registered in {manifest_path}")
    return 0


def verify(out_dir, manifest_path=None):
    if manifest_path is None:
        manifest_path = os.path.join(out_dir, "MANIFEST.json")
    if not os.path.exists(manifest_path):
        print(f"[FAIL] Manifest not found: {manifest_path}")
        return 1

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    bad = 0
    total = len(manifest["files"])
    print(f"\n--- Verifying {total} files against {os.path.basename(manifest_path)} ---")

    for rel, info in sorted(manifest["files"].items()):
        path = os.path.join(out_dir, *rel.split("/"))
        if not os.path.exists(path):
            print(f"[MISSING] {rel}")
            bad += 1
            continue

        if "content_sha256" in info and info["content_sha256"]:
            cur_content = compute_toy_content_hash_subprocess(path)
            if cur_content != info["content_sha256"]:
                print(f"[CONTENT_HASH] {rel} (expected {info['content_sha256']}, got {cur_content})")
                bad += 1
            continue

        size = os.path.getsize(path)
        expected_size = info.get("bytes", info.get("size"))
        if size != expected_size:
            print(f"[SIZE]    {rel} (expected {expected_size}, got {size})")
            bad += 1
            continue

        h = sha256_of(path)
        if h != info.get("sha256"):
            print(f"[HASH]    {rel}")
            bad += 1

    if bad:
        print(f"\n[FAIL] {bad} of {total} files failed verification.")
        return 1
    print(f"[OK] All {total} files verified against {os.path.basename(manifest_path)}")
    return 0


def list_files(out_dir, manifest_path=None):
    if manifest_path is None:
        manifest_path = os.path.join(out_dir, "MANIFEST.json")
    if not os.path.exists(manifest_path):
        print(f"[FAIL] Manifest not found: {manifest_path}")
        return 1

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    print(f"\n=== Offline Data Cache Listing ({len(manifest['files'])} files) ===")
    for rel, info in sorted(manifest["files"].items()):
        size = info.get("bytes", info.get("size", 0))
        h = info.get("sha256", "")[:12]
        c_hash = f" content={info['content_sha256'][:10]}" if "content_sha256" in info else ""
        print(f"  {rel:<45} {size:>10} bytes  sha256={h}...{c_hash}")
    return 0


def show_stats(out_dir):
    print("\n================ DATASET CHARACTERISTICS & STATISTICS ================")


    print("\n[UCI Datasets] (Hernández-Lobato & Adams 2015 Protocol)")
    print(f"{'Dataset':<10} | {'Rows (n)':<9} | {'Feats (d)':<9} | {'Splits':<6} | {'Target Min':<12} | {'Target Max':<12} | {'Target Mean':<12}")
    print("-" * 85)

    for name in sorted(UCI_DATASETS):
        ds_dir = os.path.join(out_dir, "uci", name)
        data_path = os.path.join(ds_dir, "data.txt")
        t_idx_path = os.path.join(ds_dir, "index_target.txt")
        n_splits_path = os.path.join(ds_dir, "n_splits.txt")

        if not os.path.exists(data_path):
            continue

        target_col = read_int_tokens(t_idx_path)[0]
        n_splits = read_int_tokens(n_splits_path)[0] if os.path.exists(n_splits_path) else DEFAULT_SPLITS.get(name, 20)

        targets = []
        n_cols = 0
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if not parts:
                    continue
                n_cols = len(parts)
                targets.append(float(parts[target_col]))

        n_rows = len(targets)
        t_min = min(targets)
        t_max = max(targets)
        t_mean = sum(targets) / max(1, n_rows)
        n_feats = n_cols - 1

        print(f"{name:<10} | {n_rows:<9} | {n_feats:<9} | {n_splits:<6} | {t_min:<12.4f} | {t_max:<12.4f} | {t_mean:<12.4f}")


    print("\n[ETTh1 Dataset] (Informer Protocol)")
    ett_path = os.path.join(out_dir, "ett", "ETTh1.csv")
    if os.path.exists(ett_path):
        dates = []
        ots = []
        with open(ett_path, "r", encoding="utf-8") as f:
            header = f.readline().strip().split(",")
            ot_idx = header.index("OT")
            for line in f:
                parts = line.strip().split(",")
                if len(parts) > ot_idx:
                    dates.append(parts[0])
                    ots.append(float(parts[ot_idx]))

        print(f"  Rows (n)    : {len(ots)}")
        print(f"  Columns (d) : {header}")
        print(f"  Date Range  : {dates[0]} to {dates[-1]}")
        print(f"  OT Min/Max  : {min(ots):.4f} / {max(ots):.4f} (Mean: {sum(ots)/len(ots):.4f})")


    print("\n[Synthetic Toy Datasets] (Stages 1–3 + Bounded Truncated)")
    cmd = [
        sys.executable,
        "-c",
        """
import os, glob, pandas as pd
toy_dir = r'""" + os.path.join(out_dir, "toy") + """'
files = sorted(glob.glob(os.path.join(toy_dir, '*.xlsx')))
print(f"{'Filename':<38} | {'Rows':<7} | {'Val Min':<9} | {'Val Max':<9} | {'Val Mean':<9} | {'Std Mean':<9}")
print('-' * 92)
for f in files:
    df = pd.read_excel(f)
    name = os.path.basename(f)
    v = df['Value'].values
    s = df['True_Std'].values
    print(f"{name:<38} | {len(v):<7} | {v.min():<9.4f} | {v.max():<9.4f} | {v.mean():<9.4f} | {s.mean():<9.4f}")
""",
    ]
    try:
        subprocess.run(cmd, cwd=HERE)
    except Exception as e:
        print(f"[WARN] Error running toy stats: {e}")

    print("======================================================================\n")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Download, prepare, and verify the offline data cache.")
    ap.add_argument("--out", default=DEFAULT_OUT, help="Cache directory (default: ./data_cache)")
    ap.add_argument("--force", action="store_true", help="Re-download or regenerate all files")
    ap.add_argument("--toy", action="store_true", help="Prepare synthetic toy datasets only")
    ap.add_argument("--uci", action="store_true", help="Prepare UCI benchmark datasets only")
    ap.add_argument("--ett", action="store_true", help="Prepare ETTh1 dataset only")
    ap.add_argument("--verify", action="store_true", help="Offline integrity verification")
    ap.add_argument("--manifest", default=None, help="Manifest file to verify against")
    ap.add_argument("--list", action="store_true", help="List all registered cache files")
    ap.add_argument("--stats", action="store_true", help="Print dataset dimensions and statistics")

    args = ap.parse_args()

    if args.list:
        return list_files(args.out, args.manifest)
    if args.verify:
        return verify(args.out, args.manifest)
    if args.stats:
        return show_stats(args.out)


    specific = args.toy or args.uci or args.ett
    do_toy = args.toy or not specific
    do_uci = args.uci or not specific
    do_ett = args.ett or not specific

    return prepare(args.out, force=args.force, do_toy=do_toy, do_uci=do_uci, do_ett=do_ett)


if __name__ == "__main__":
    sys.exit(main())
