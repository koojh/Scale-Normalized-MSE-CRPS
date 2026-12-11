from contextlib import contextmanager
import csv
import io
import math
import os
import re
import subprocess
import time

import numpy as np
import pandas as pd

try:
    import fcntl
except ImportError:
    fcntl = None

try:
    import msvcrt
except ImportError:
    msvcrt = None

import config

DEFAULT_MAX_OUTPUT_BYTES = 45 * 1024 * 1024
_SHARD_META_SPLIT_KEY = "__split_keys__"

RESULTS_COLUMNS = [

    "benchmark",
    "dataset",
    "scenario",
    "split_idx",
    "seed",
    "backbone",
    "loss_name",
    "loss_param",
    "eval_dist",
    "es_metric",
    "hidden_units",
    "n_hidden_layers",
    "dropout_rate",
    "mc_samples",
    "ensemble_M",
    "tcrps_a_std",
    "ablation",
    "code_version",

    "best_epoch",
    "total_epochs",
    "switch_epoch",
    "train_time_sec",
    "diverged",
    "n_members_diverged",
    "val_crps_best",
    "val_loss_best",

    "RMSE",
    "RMSE_mu",
    "RMSE_mu_hinoise",
    "MAE_sigma",
    "W2",
    "CRPS_cf",
    "NLL_mix",
    "NLL_mm",
    "CRPS",
    "PICP_95",
    "MPIW_95",
    "Calib_Err",
    "Aleatoric_Std_MAE",
    "Aleatoric_Std_Corr",

    "Horizon_Step",
    "CRPS_mean",
    "PICP_t+1",
    "MPIW_t+1",
    "Aleatoric_Std_MAE_t+1",
]

CURVES_COLUMNS = [
    "run_key",
    "epoch",
    "stage",
    "train_loss",
    "val_loss_own",
    "val_mse",
    "val_crps",
    "val_nll",
    "sigma_mean",
    "sigma_min",
    "grad_norm_mu",
    "grad_norm_logvar",
    "lr",
]

def get_code_version() -> str:

    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=config.PATHS["root"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return out if out else "nogit"
    except Exception:
        return "nogit"

def build_run_key(benchmark: str, dataset: str, scenario: str, backbone: str,
                  loss_name: str, loss_param: str, eval_dist: str, es_metric: str,
                  split_idx: str, seed: str, ablation: str = "none") -> str:

    base = f"{benchmark}|{dataset}|{scenario}|{backbone}|{loss_name}|{loss_param}|{eval_dist}|{es_metric}|{split_idx}|{seed}"
    if ablation and ablation != "none":
        return f"{base}|{ablation}"
    return base

def _extract_row_key(row: dict) -> str:

    return build_run_key(
        benchmark=row.get("benchmark", ""),
        dataset=row.get("dataset", ""),
        scenario=row.get("scenario", ""),
        backbone=row.get("backbone", ""),
        loss_name=row.get("loss_name", ""),
        loss_param=str(row.get("loss_param", "")),
        eval_dist=row.get("eval_dist", "normal"),
        es_metric=row.get("es_metric", "own"),
        split_idx=str(row.get("split_idx", "0")),
        seed=str(row.get("seed", "")),
        ablation=row.get("ablation", "none"),
    )

def get_max_output_bytes(max_file_bytes: int = None) -> int:

    if max_file_bytes is not None:
        return max(1, int(max_file_bytes))
    env_val = os.environ.get("BNN_MAX_SHARD_BYTES")
    if env_val:
        return max(1, int(env_val))
    return max(1, int(config.CONFIG.get("max_output_file_bytes", DEFAULT_MAX_OUTPUT_BYTES)))

def shard_path(base_path: str, part_idx: int) -> str:

    if part_idx <= 0:
        return base_path
    stem, ext = os.path.splitext(base_path)
    return f"{stem}_part{part_idx:03d}{ext}"

def parse_shard_index(base_path: str, candidate_path: str):

    base_abs = os.path.abspath(base_path)
    cand_abs = os.path.abspath(candidate_path)
    if os.path.dirname(base_abs) != os.path.dirname(cand_abs):
        return None
    base_name = os.path.basename(base_abs)
    cand_name = os.path.basename(cand_abs)
    if cand_name == base_name:
        return 0
    stem, ext = os.path.splitext(base_name)
    match = re.match(rf"^{re.escape(stem)}_part(\d+){re.escape(ext)}$", cand_name)
    return int(match.group(1)) if match else None

def list_sharded_files(base_path: str) -> list:

    parent_abs = os.path.dirname(os.path.abspath(base_path))
    if not os.path.isdir(parent_abs):
        return []
    base_dir = os.path.dirname(base_path)
    shards = []
    for entry in os.listdir(parent_abs):
        full = os.path.join(base_dir, entry) if base_dir else entry
        if not os.path.isfile(full):
            continue
        idx = parse_shard_index(base_path, full)
        if idx is not None:
            shards.append((idx, full))
    shards.sort(key=lambda item: item[0])
    return [p for _, p in shards]

def list_csv_shards(base_csv_path: str) -> list:

    return list_sharded_files(base_csv_path)

def sharded_csv_exists(base_csv_path: str) -> bool:

    return len(list_sharded_files(base_csv_path)) > 0

def sharded_npz_exists(npz_path: str) -> bool:

    return len(list_sharded_files(npz_path)) > 0

def remove_sharded_files(base_path: str, keep_part0: bool = False) -> None:

    for path in list_sharded_files(base_path):
        if keep_part0 and parse_shard_index(base_path, path) == 0:
            continue
        if os.path.exists(path):
            os.remove(path)

@contextmanager
def _acquire_file_lock(lock_path: str, timeout: float = 60.0):

    parent = os.path.dirname(os.path.abspath(lock_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(lock_path, "a+b") as lock_f:
        if fcntl is not None:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        elif msvcrt is not None:
            lock_f.seek(0, os.SEEK_END)
            if lock_f.tell() == 0:
                lock_f.write(b"\0")
                lock_f.flush()
            deadline = time.monotonic() + timeout
            acquired = False
            try:
                while True:
                    lock_f.seek(0)
                    try:
                        msvcrt.locking(lock_f.fileno(), msvcrt.LK_NBLCK, 1)
                        acquired = True
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out waiting for file lock: {lock_path}")
                        time.sleep(0.005)
                yield
            finally:
                if acquired:
                    lock_f.seek(0)
                    msvcrt.locking(lock_f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            yield

def _serialize_csv_header(columns: list) -> bytes:
    buf = io.StringIO()
    csv.writer(buf).writerow(columns)
    return buf.getvalue().encode("utf-8")

def _serialize_csv_row(columns: list, row_dict: dict) -> bytes:
    buf = io.StringIO()
    csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore").writerow(row_dict)
    return buf.getvalue().encode("utf-8")

def iter_sharded_csv_chunks(base_csv_path: str, chunksize: int = 50000, **read_csv_kwargs):

    shards = list_sharded_files(base_csv_path)
    for shard in shards:
        reader = pd.read_csv(shard, chunksize=chunksize, **read_csv_kwargs)
        for chunk in reader:
            yield chunk

def read_sharded_csv(base_csv_path: str, filter_fn=None, chunksize: int = 50000, **read_csv_kwargs) -> pd.DataFrame:

    shards = list_sharded_files(base_csv_path)
    if not shards:
        return pd.DataFrame()

    if filter_fn is not None:
        matched = []
        for chunk in iter_sharded_csv_chunks(base_csv_path, chunksize=chunksize, **read_csv_kwargs):
            sub = chunk[filter_fn(chunk)]
            if not sub.empty:
                matched.append(sub)
        return pd.concat(matched, ignore_index=True) if matched else pd.DataFrame()

    if len(shards) == 1:
        return pd.read_csv(shards[0], **read_csv_kwargs)
    frames = [pd.read_csv(s, **read_csv_kwargs) for s in shards]
    non_empty = [f for f in frames if not f.empty]
    if non_empty:
        return pd.concat(non_empty, ignore_index=True)
    return frames[0]

def save_sharded_dataframe_csv(
    df: pd.DataFrame,
    base_csv_path: str,
    max_file_bytes: int = None,
    index: bool = False,
) -> list:

    limit = get_max_output_bytes(max_file_bytes)
    parent = os.path.dirname(os.path.abspath(base_csv_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    remove_sharded_files(base_csv_path, keep_part0=False)

    if df.empty:
        df.to_csv(base_csv_path, index=index, encoding="utf-8")
        return [base_csv_path]

    header_bytes = df.iloc[:0].to_csv(index=index).encode("utf-8")
    if len(df) <= 50000:
        full_bytes = df.to_csv(index=index).encode("utf-8")
        if len(full_bytes) <= limit:
            with open(base_csv_path, "wb") as f_out:
                f_out.write(full_bytes)
            return [base_csv_path]

    written = []
    part_idx = 0
    curr_path = shard_path(base_csv_path, part_idx)
    f_out = open(curr_path, "wb")
    f_out.write(header_bytes)
    curr_size = len(header_bytes)
    written.append(curr_path)

    try:
        batch_rows = 1000
        for start in range(0, len(df), batch_rows):
            sub = df.iloc[start : start + batch_rows]
            batch_bytes = sub.to_csv(header=False, index=index).encode("utf-8")
            if curr_size + len(batch_bytes) <= limit:
                f_out.write(batch_bytes)
                curr_size += len(batch_bytes)
                continue

            for row_i in range(len(sub)):
                row_bytes = sub.iloc[row_i : row_i + 1].to_csv(header=False, index=index).encode("utf-8")
                if curr_size > len(header_bytes) and curr_size + len(row_bytes) > limit:
                    f_out.close()
                    part_idx += 1
                    curr_path = shard_path(base_csv_path, part_idx)
                    f_out = open(curr_path, "wb")
                    f_out.write(header_bytes)
                    curr_size = len(header_bytes)
                    written.append(curr_path)
                f_out.write(row_bytes)
                curr_size += len(row_bytes)
    finally:
        if not f_out.closed:
            f_out.close()

    return written

def save_sharded_excel(
    df: pd.DataFrame,
    base_xlsx_path: str,
    max_file_bytes: int = None,
    index: bool = False,
) -> list:

    limit = get_max_output_bytes(max_file_bytes)
    parent = os.path.dirname(os.path.abspath(base_xlsx_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    remove_sharded_files(base_xlsx_path, keep_part0=False)
    df.to_excel(base_xlsx_path, index=index)
    if len(df) <= 1 or os.path.getsize(base_xlsx_path) <= limit:
        return [base_xlsx_path]

    single_size = os.path.getsize(base_xlsx_path)
    os.remove(base_xlsx_path)
    est_parts = max(2, math.ceil(single_size / max(1, int(limit * 0.75))))
    step = max(1, math.ceil(len(df) / est_parts))

    written = []
    part_idx = 0
    pos = 0
    while pos < len(df):
        end = min(len(df), pos + step)
        while True:
            out_path = shard_path(base_xlsx_path, part_idx)
            df.iloc[pos:end].to_excel(out_path, index=index)
            if os.path.getsize(out_path) <= limit or (end - pos) <= 1:
                break
            end = pos + max(1, (end - pos) // 2)
        written.append(out_path)
        pos = end
        part_idx += 1
    return written

def read_sharded_excel(base_xlsx_path: str) -> pd.DataFrame:

    shards = list_sharded_files(base_xlsx_path)
    if not shards:
        return pd.DataFrame()
    if len(shards) == 1:
        return pd.read_excel(shards[0])
    frames = [pd.read_excel(s) for s in shards]
    non_empty = [f for f in frames if not f.empty]
    return pd.concat(non_empty, ignore_index=True) if non_empty else frames[0]

def _save_npz_homogeneous(
    npz_path: str,
    arr_dict: dict,
    split_keys: list,
    limit: int,
    est_size: int,
    start_part_idx: int = 1,
) -> list:

    total_len = arr_dict[split_keys[0]].shape[0]
    static_arrays = {k: v for k, v in arr_dict.items() if k not in split_keys}
    est_parts = max(2, math.ceil(est_size / max(1, int(limit * 0.75))))
    step = max(1, math.ceil(total_len / est_parts))

    written = []
    part_idx = start_part_idx
    pos = 0
    while pos < total_len:
        end = min(total_len, pos + step)
        while True:
            out_path = shard_path(npz_path, part_idx)
            payload = {k: arr_dict[k][pos:end] for k in split_keys}
            payload[_SHARD_META_SPLIT_KEY] = np.array(split_keys)
            if part_idx == start_part_idx:
                payload.update(static_arrays)
            np.savez_compressed(out_path, **payload)
            if os.path.getsize(out_path) <= limit or (end - pos) <= 1:
                break
            end = pos + max(1, (end - pos) // 2)
        written.append(out_path)
        pos = end
        part_idx += 1
    return written

def _save_npz_heterogeneous(npz_path: str, arr_dict: dict, limit: int) -> list:

    written = []
    part_idx = 1
    curr_payload = {}

    def _flush_curr():
        nonlocal part_idx, curr_payload
        if not curr_payload:
            return
        out_path = shard_path(npz_path, part_idx)
        np.savez_compressed(out_path, **curr_payload)
        written.append(out_path)
        part_idx += 1
        curr_payload = {}

    for key, arr in arr_dict.items():
        probe_path = shard_path(npz_path, part_idx)
        candidate = dict(curr_payload)
        candidate[key] = arr
        np.savez_compressed(probe_path, **candidate)
        if os.path.getsize(probe_path) <= limit:
            curr_payload = candidate
            continue

        if os.path.exists(probe_path):
            os.remove(probe_path)

        if curr_payload:
            _flush_curr()
            probe_path = shard_path(npz_path, part_idx)
            np.savez_compressed(probe_path, **{key: arr})
            if os.path.getsize(probe_path) <= limit:
                curr_payload = {key: arr}
                continue
            key_size = os.path.getsize(probe_path)
            os.remove(probe_path)
        else:
            key_size = limit * 2

        if arr.ndim >= 1 and arr.shape[0] > 1:
            key_shards = _save_npz_homogeneous(
                npz_path, {key: arr}, [key], limit, key_size, start_part_idx=part_idx
            )
            written.extend(key_shards)
            part_idx += len(key_shards)
        else:
            np.savez_compressed(probe_path, **{key: arr})
            written.append(probe_path)
            part_idx += 1

    _flush_curr()
    return written

def save_npz_sharded(npz_path: str, max_file_bytes: int = None, **arrays) -> list:

    limit = get_max_output_bytes(max_file_bytes)
    parent = os.path.dirname(os.path.abspath(npz_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    remove_sharded_files(npz_path, keep_part0=False)
    arr_dict = {k: np.asarray(v) for k, v in arrays.items()}
    np.savez_compressed(npz_path, **arr_dict)
    single_size = os.path.getsize(npz_path)
    if single_size <= limit:
        return [npz_path]

    os.remove(npz_path)
    sliceable_lens = {arr.shape[0] for arr in arr_dict.values() if arr.ndim >= 1 and arr.shape[0] > 1}
    if len(sliceable_lens) == 1:
        common_len = next(iter(sliceable_lens))
        split_keys = [k for k, arr in arr_dict.items() if arr.ndim >= 1 and arr.shape[0] == common_len]
        return _save_npz_homogeneous(npz_path, arr_dict, split_keys, limit, single_size)
    return _save_npz_heterogeneous(npz_path, arr_dict, limit)

def load_npz_sharded(npz_path: str) -> dict:

    shards = list_sharded_files(npz_path)
    if not shards:
        raise FileNotFoundError(f"No .npz archive found at {npz_path}")

    result = {}
    split_parts = {}
    for shard in shards:
        with np.load(shard) as data:
            files = data.files
            split_keys = set(data[_SHARD_META_SPLIT_KEY].tolist()) if _SHARD_META_SPLIT_KEY in files else set()
            for key in files:
                if key == _SHARD_META_SPLIT_KEY:
                    continue
                if key in split_keys:
                    split_parts.setdefault(key, []).append(data[key])
                else:
                    result[key] = data[key]

    for key, chunks in split_parts.items():
        result[key] = np.concatenate(chunks, axis=0)
    return result

class ResultsTracker:

    def __init__(
        self,
        benchmark: str,
        backbone: str,
        smoke: bool = False,
        overwrite: bool = False,
        max_file_bytes: int = None,
        read_only: bool = False,
    ):
        self.benchmark = benchmark
        self.backbone = backbone
        self.smoke = smoke
        self.overwrite = overwrite
        self.read_only = read_only
        self.max_file_bytes = get_max_output_bytes(max_file_bytes)

        base_res_dir = os.path.join(config.PATHS["results"], "smoke") if smoke else config.PATHS["results"]
        self.base_dir = base_res_dir
        self.out_dir = os.path.join(base_res_dir, benchmark)
        self.results_path = os.path.join(self.out_dir, f"results_{backbone}.csv")
        self.curves_path = os.path.join(self.out_dir, f"curves_{backbone}.csv")

        self.existing_keys = set()
        if self.read_only:
            self._load_existing_keys_readonly()
        else:
            os.makedirs(self.out_dir, exist_ok=True)
            self._init_results_file()
            self._init_curves_file()

    def _load_existing_keys_readonly(self):

        if self.overwrite:
            return
        for shard in list_csv_shards(self.results_path):
            try:
                with open(shard, "r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        self.existing_keys.add(_extract_row_key(row))
            except Exception as e:
                print(f"[WARN] Error reading existing results from {shard}: {e}")

    def get_results_paths(self) -> list:

        return list_csv_shards(self.results_path)

    def get_curves_paths(self) -> list:

        return list_csv_shards(self.curves_path)

    def _init_csv_with_header(self, path: str, columns: list) -> None:
        header_bytes = _serialize_csv_header(columns)
        with open(path, "wb") as f_out:
            f_out.write(header_bytes)
            f_out.flush()
            os.fsync(f_out.fileno())

    def _init_results_file(self):

        with _acquire_file_lock(f"{self.results_path}.lock"):
            shards = list_csv_shards(self.results_path)
            if shards and not self.overwrite:
                for shard in shards:
                    try:
                        rows = []
                        needs_rewrite = False
                        with open(shard, "r", encoding="utf-8") as f:
                            reader = csv.DictReader(f)
                            fieldnames = reader.fieldnames or []
                            if fieldnames != RESULTS_COLUMNS:
                                needs_rewrite = True
                            for row in reader:
                                rows.append(row)
                                self.existing_keys.add(_extract_row_key(row))

                        if needs_rewrite:
                            with open(shard, "w", newline="", encoding="utf-8") as f:
                                writer = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS, extrasaction="ignore")
                                writer.writeheader()
                                for r in rows:
                                    if "ablation" not in r or not r["ablation"]:
                                        r["ablation"] = "none"
                                    writer.writerow(r)
                    except Exception as e:
                        print(f"[WARN] Error reading existing results from {shard}: {e}")
            else:
                remove_sharded_files(self.results_path, keep_part0=False)
                self._init_csv_with_header(self.results_path, RESULTS_COLUMNS)

    def _init_curves_file(self):

        with _acquire_file_lock(f"{self.curves_path}.lock"):
            shards = list_csv_shards(self.curves_path)
            if self.overwrite or not shards:
                remove_sharded_files(self.curves_path, keep_part0=False)
                self._init_csv_with_header(self.curves_path, CURVES_COLUMNS)

    def _append_sharded_csv_row(self, base_path: str, columns: list, row_dict: dict) -> str:

        header_bytes = _serialize_csv_header(columns)
        row_bytes = _serialize_csv_row(columns, row_dict)

        with _acquire_file_lock(f"{base_path}.lock"):
            shards = list_csv_shards(base_path)
            if not shards:
                target_path = base_path
                self._init_csv_with_header(target_path, columns)
            else:
                latest_path = shards[-1]
                curr_size = os.path.getsize(latest_path)
                if curr_size > len(header_bytes) and curr_size + len(row_bytes) > self.max_file_bytes:
                    max_idx = max(parse_shard_index(base_path, s) or 0 for s in shards)
                    target_path = shard_path(base_path, max_idx + 1)
                    self._init_csv_with_header(target_path, columns)
                else:
                    target_path = latest_path

            with open(target_path, "ab") as f_out:
                f_out.write(row_bytes)
                f_out.flush()
                os.fsync(f_out.fileno())
        return target_path

    def has_run(self, run_key: str) -> bool:

        if self.overwrite:
            return False
        return run_key in self.existing_keys

    def record_run(self, row_dict: dict):

        if self.read_only:
            raise RuntimeError("Cannot write to a read-only ResultsTracker.")
        self._append_sharded_csv_row(self.results_path, RESULTS_COLUMNS, row_dict)
        self.existing_keys.add(_extract_row_key(row_dict))

    def record_curve_epoch(self, curve_dict: dict):

        if self.read_only:
            raise RuntimeError("Cannot write to a read-only ResultsTracker.")
        self._append_sharded_csv_row(self.curves_path, CURVES_COLUMNS, curve_dict)

def split_oversized_file(path: str, max_file_bytes: int = None) -> list:

    limit = get_max_output_bytes(max_file_bytes)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    if os.path.getsize(path) <= limit:
        return [path]

    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(path)
        return save_sharded_dataframe_csv(df, path, max_file_bytes=limit, index=False)
    if ext == ".npz":
        data = load_npz_sharded(path)
        return save_npz_sharded(path, max_file_bytes=limit, **data)
    if ext == ".xlsx":
        df = pd.read_excel(path)
        return save_sharded_excel(df, path, max_file_bytes=limit, index=False)
    raise ValueError(f"Unsupported file extension for sharding: {ext}")
