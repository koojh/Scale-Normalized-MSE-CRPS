import os
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt

def _filter_primary_rows(df: pd.DataFrame, ablation: str = None, exclude_diverged: bool = False) -> pd.DataFrame:

    df_work = df.copy()
    if "eval_dist" in df_work.columns:
        df_work = df_work[df_work["eval_dist"].fillna("normal").astype(str) == "normal"]
    if "ablation" in df_work.columns:
        abl_norm = df_work["ablation"].fillna("none").astype(str).str.strip().replace("", "none")
        if ablation is not None:
            target = str(ablation).strip() or "none"
            df_work = df_work[abl_norm == target]
        else:
            uniq = set(abl_norm.unique())
            if "none" in uniq and len(uniq) > 1:
                df_work = df_work[abl_norm == "none"]
    if exclude_diverged:
        if "diverged" in df_work.columns:
            div_mask = df_work["diverged"].astype(str).str.lower().isin(["true", "1"])
            if "n_members_diverged" in df_work.columns:
                mem_div = pd.to_numeric(df_work["n_members_diverged"], errors="coerce").fillna(0) > 0
                div_mask = div_mask | mem_div
            df_work = df_work[~div_mask]
    return df_work

def holm_bonferroni_correction(p_values: list) -> list:

    m = len(p_values)
    if m == 0:
        return []

    indexed_p = sorted(enumerate(p_values), key=lambda x: x[1])
    adj_p = [0.0] * m
    running_max = 0.0

    for rank, (orig_idx, p_val) in enumerate(indexed_p):
        multiplier = m - rank
        val = min(1.0, multiplier * p_val)
        running_max = max(running_max, val)
        adj_p[orig_idx] = running_max

    return adj_p

def get_method_identifier(row: pd.Series) -> str:

    loss_name = str(row.get("loss_name", "")).strip()
    loss_param = row.get("loss_param", "")
    if loss_name in (
        "hybrid",
        "beta_nll",
        "hybrid_tcrps",
        "hybrid_tcrps_tmean",
        "hybrid_norm",
        "hybrid_norm_ep1",
        "hybrid_rmse",
        "mse_nll",
    ):
        try:
            lp_f = float(loss_param)
            if not np.isnan(lp_f):
                return f"{loss_name}:{lp_f:g}"
        except (ValueError, TypeError):
            pass
    lp_str = str(loss_param).strip()
    if lp_str and lp_str.lower() != "nan" and loss_name not in ("nll", "crps", "tcrps", "two_stage_nll", "two_stage_crps", "faithful", "mse_only"):
        return f"{loss_name}:{lp_str}"
    return loss_name

def paired_wilcoxon(df: pd.DataFrame, metric: str, method_a: str, method_b: str,
                    group_cols: list = None, alternative: str = "two-sided",
                    ablation: str = None) -> pd.DataFrame:

    if df.empty:
        return pd.DataFrame()

    df_work = _filter_primary_rows(df, ablation=ablation, exclude_diverged=False)
    if "scenario" in df_work.columns:
        df_work["scenario"] = df_work["scenario"].fillna("")
    if "method" not in df_work.columns:
        df_work["method"] = df_work.apply(get_method_identifier, axis=1)

    if group_cols is None:
        group_cols = ["benchmark", "dataset"]
        if "scenario" in df_work.columns and df_work["scenario"].nunique() > 1:
            group_cols.append("scenario")

    records = []
    groups = df_work.groupby(group_cols, dropna=False)

    for g_key, g_df in groups:

        pair_key = "split_idx" if ("split_idx" in g_df.columns and g_df["split_idx"].nunique() > 1) else "seed"

        df_a = g_df[g_df["method"] == method_a].set_index(pair_key)
        df_b = g_df[g_df["method"] == method_b].set_index(pair_key)

        common_keys = df_a.index.intersection(df_b.index)
        if len(common_keys) == 0:
            continue

        valid_a = []
        valid_b = []
        diverged_count = 0

        for k in common_keys:
            row_a = df_a.loc[k]
            row_b = df_b.loc[k]

            if isinstance(row_a, pd.DataFrame):
                row_a = row_a.iloc[0]
            if isinstance(row_b, pd.DataFrame):
                row_b = row_b.iloc[0]

            div_a = str(row_a.get("diverged", False)).lower() in ("true", "1")
            div_b = str(row_b.get("diverged", False)).lower() in ("true", "1")
            val_a = row_a.get(metric, np.nan)
            val_b = row_b.get(metric, np.nan)

            try:
                val_a = float(val_a)
                val_b = float(val_b)
            except (ValueError, TypeError):
                div_a = True

            if div_a or div_b or np.isnan(val_a) or np.isnan(val_b):
                diverged_count += 1
            else:
                valid_a.append(val_a)
                valid_b.append(val_b)

        n_valid = len(valid_a)
        if n_valid < 1:
            records.append({
                "group": str(g_key),
                "metric": metric,
                "method_a": method_a,
                "method_b": method_b,
                "n": 0,
                "statistic": np.nan,
                "p_raw": 1.0,
                "median_diff": np.nan,
                "win_a": 0,
                "tie": 0,
                "loss_a": 0,
                "diverged_excluded": diverged_count,
            })
            continue

        arr_a = np.array(valid_a)
        arr_b = np.array(valid_b)
        diffs = arr_a - arr_b

        win_a = int(np.sum(arr_a < arr_b))
        tie = int(np.sum(arr_a == arr_b))
        loss_a = int(np.sum(arr_a > arr_b))
        median_diff = float(np.median(diffs))

        if np.all(diffs == 0.0) or n_valid < 2:
            stat_val = 0.0
            p_val = 1.0
        else:
            try:
                res = stats.wilcoxon(diffs, alternative=alternative)
                stat_val = float(res.statistic)
                p_val = float(res.pvalue)
            except Exception:
                stat_val = 0.0
                p_val = 1.0

        records.append({
            "group": str(g_key),
            "metric": metric,
            "method_a": method_a,
            "method_b": method_b,
            "n": n_valid,
            "statistic": stat_val,
            "p_raw": p_val,
            "median_diff": median_diff,
            "win_a": win_a,
            "tie": tie,
            "loss_a": loss_a,
            "diverged_excluded": diverged_count,
        })

    if not records:
        return pd.DataFrame()

    res_df = pd.DataFrame(records)
    res_df["p_holm"] = holm_bonferroni_correction(res_df["p_raw"].tolist())
    res_df["sig_0.05"] = res_df["p_holm"] < 0.05
    return res_df

def friedman_nemenyi(df: pd.DataFrame, metric: str, methods: list, block_cols: list = None,
                     ablation: str = None) -> dict:

    df_work = _filter_primary_rows(df, ablation=ablation, exclude_diverged=True)
    if "method" not in df_work.columns:
        df_work["method"] = df_work.apply(get_method_identifier, axis=1)

    df_work = df_work[df_work["method"].isin(methods)]
    if block_cols is None:
        block_cols = ["dataset"]

    pivot = df_work.pivot_table(index=block_cols, columns="method", values=metric, aggfunc="mean")
    available_methods = [m for m in methods if m in pivot.columns]
    pivot = pivot[available_methods].dropna(how="any") if available_methods else pd.DataFrame()

    N = len(pivot)
    k = len(available_methods)

    if N < 2 or k < 2:
        return {
            "ranks": {m: float(i + 1) for i, m in enumerate(methods)},
            "friedman_stat": 0.0,
            "friedman_p_value": 1.0,
            "iman_davenport_stat": 0.0,
            "iman_davenport_p_value": 1.0,
            "p_value": 1.0,
            "cd": 0.5,
            "N": N,
            "k": len(methods),
            "methods": methods,
        }

    ranks_mat = stats.rankdata(pivot[available_methods].values, axis=1)
    mean_ranks = np.mean(ranks_mat, axis=0)
    ranks_dict = {available_methods[i]: float(mean_ranks[i]) for i in range(k)}
    for m in methods:
        if m not in ranks_dict:
            ranks_dict[m] = float(k + 1)

    sum_r2 = np.sum(mean_ranks ** 2)
    chi2_F = (12.0 * N / (k * (k + 1.0))) * (sum_r2 - (k * ((k + 1.0) ** 2) / 4.0))
    friedman_p_val = float(stats.chi2.sf(chi2_F, k - 1)) if np.isfinite(chi2_F) else 1.0

    denom = (N * (k - 1.0)) - chi2_F
    if not np.isfinite(chi2_F) or not np.isfinite(denom):
        F_F = float("nan")
        p_val = 1.0
    elif denom > 1e-12:
        F_F = ((N - 1.0) * chi2_F) / denom
        df1 = k - 1
        df2 = (k - 1) * (N - 1)
        p_val = float(stats.f.sf(F_F, df1, df2))
    else:
        F_F = float("inf")
        p_val = 0.0

    try:
        q_alpha = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2.0)
    except Exception:

        q_table = {
            2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
            7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268
        }
        q_alpha = q_table.get(k, 3.20)

    cd = float(q_alpha * np.sqrt((k * (k + 1.0)) / (6.0 * N)))

    return {
        "ranks": ranks_dict,
        "friedman_stat": float(chi2_F),
        "friedman_p_value": friedman_p_val,
        "iman_davenport_stat": float(F_F),
        "iman_davenport_p_value": p_val,
        "p_value": p_val,
        "cd": cd,
        "N": N,
        "k": k,
        "methods": methods,
    }

def critical_difference_diagram(ranks: dict, cd: float, method_names: list = None, save_path: str = None, title: str = None):

    if not ranks:
        return

    items = sorted(ranks.items(), key=lambda x: x[1])
    methods = [it[0] for it in items]
    r_vals = [it[1] for it in items]
    k = len(methods)

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    ax.set_xlim(0.4, k + 2.6)
    ax.set_ylim(-0.25, 1.38)

    ax.plot([1, k], [1.0, 1.0], color="black", lw=2)
    for r in range(1, k + 1):
        ax.plot([r, r], [0.97, 1.03], color="black", lw=1.5)
        ax.text(r, 1.06, str(r), ha="center", va="bottom", fontsize=11, fontweight="bold")

    cd_start = 1.0
    cd_end = min(k, cd_start + cd)
    ax.plot([cd_start, cd_end], [1.22, 1.22], color="firebrick", lw=3.0)
    ax.plot([cd_start, cd_start], [1.20, 1.24], color="firebrick", lw=2)
    ax.plot([cd_end, cd_end], [1.20, 1.24], color="firebrick", lw=2)
    ax.text((cd_start + cd_end) / 2.0, 1.26, f"Nemenyi CD = {cd:.2f} (α = 0.05)", ha="center", va="bottom",
            color="firebrick", fontsize=10.5, fontweight="bold")

    if title:
        ax.text((1 + k) / 2.0, 1.35, title, ha="center", va="bottom", fontsize=12, fontweight="bold")

    y_offsets = np.linspace(0.80, 0.12, k)
    for i, (m, r) in enumerate(zip(methods, r_vals)):
        y_pos = y_offsets[i]
        is_ours = "hybrid" in m.lower()
        pt_color = "#d35400" if is_ours else "#2980b9"
        fw = "bold" if is_ours else "normal"
        ax.plot(r, 1.0, marker="o", color=pt_color, markersize=8 if is_ours else 6.5)
        ax.plot([r, r], [1.0, y_pos], color=pt_color if is_ours else "#7f8c8d", lw=1.5 if is_ours else 1.0, linestyle=":")
        ax.text(r + 0.08, y_pos, f"{m} ({r:.2f})", ha="left", va="center", fontsize=10.5, fontweight=fw, color=pt_color if is_ours else "black")

    clique_y = 0.02
    max_j_drawn = -1
    for i in range(k):
        for j in range(k - 1, i, -1):
            if (r_vals[j] - r_vals[i]) <= cd:
                if j > max_j_drawn:
                    ax.plot([r_vals[i], r_vals[j]], [clique_y, clique_y], color="#34495e", lw=3.5, alpha=0.8)
                    ax.plot([r_vals[i], r_vals[j]], [clique_y, clique_y], marker="|", color="#34495e", markersize=7)
                    clique_y -= 0.055
                    max_j_drawn = j
                break

    ax.axis("off")
    plt.tight_layout()

    if save_path:
        base_dir = os.path.dirname(save_path)
        if base_dir:
            os.makedirs(base_dir, exist_ok=True)

        p_base = os.path.splitext(save_path)[0]
        plt.savefig(f"{p_base}.png", dpi=300, bbox_inches="tight")
        plt.savefig(f"{p_base}.pdf", bbox_inches="tight")
        print(f"[SAVED] CD diagram -> {p_base}.png & .pdf")
    plt.close()

def sensitivity_summary(df: pd.DataFrame, family: str = "hybrid", metrics: list = None,
                        ablation: str = None) -> pd.DataFrame:

    if df.empty:
        return pd.DataFrame()

    if metrics is None:
        metrics = ["CRPS", "RMSE"]

    df_fam = _filter_primary_rows(df[df["loss_name"] == family], ablation=ablation, exclude_diverged=True)
    if df_fam.empty:
        return pd.DataFrame()

    if "scenario" in df_fam.columns:
        df_fam["scenario"] = df_fam["scenario"].fillna("")

    df_fam["param_float"] = pd.to_numeric(df_fam["loss_param"], errors="coerce")
    df_fam = df_fam.dropna(subset=["param_float"])

    common_subset = {0.25, 0.5, 0.75}
    results = []

    group_cols = ["benchmark", "dataset"]
    if "scenario" in df_fam.columns and df_fam["scenario"].nunique() > 1:
        group_cols.append("scenario")

    for g_key, g_df in df_fam.groupby(group_cols, dropna=False):
        for scope_name, filter_set in [("full_grid", None), ("common_subset", common_subset)]:
            sub = g_df if filter_set is None else g_df[g_df["param_float"].isin(filter_set)]
            if sub["param_float"].nunique() < 2:
                continue

            for m in metrics:
                if m not in sub.columns:
                    continue

                pair_col = "split_idx" if ("split_idx" in sub.columns and sub["split_idx"].nunique() > 1) else "seed"
                piv = sub.pivot_table(index=pair_col, columns="param_float", values=m, aggfunc="mean")
                if piv.empty or piv.shape[1] < 2:
                    continue

                seed_means = piv.mean(axis=0).values
                val_std = float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0
                val_range = float(np.max(seed_means) - np.min(seed_means))
                mean_of_means = float(np.mean(seed_means))
                val_cv = float(val_std / abs(mean_of_means)) if abs(mean_of_means) > 1e-12 else 0.0

                n_seeds = len(piv)
                boot_stds = []
                boot_ranges = []
                boot_cvs = []

                rng = np.random.RandomState(42)
                for _ in range(1000):
                    boot_idx = rng.choice(n_seeds, size=n_seeds, replace=True)
                    b_means = piv.iloc[boot_idx].mean(axis=0).values
                    b_std = float(np.std(b_means, ddof=1)) if len(b_means) > 1 else 0.0
                    b_range = float(np.max(b_means) - np.min(b_means))
                    b_m = float(np.mean(b_means))
                    b_cv = float(b_std / abs(b_m)) if abs(b_m) > 1e-12 else 0.0
                    boot_stds.append(b_std)
                    boot_ranges.append(b_range)
                    boot_cvs.append(b_cv)

                std_ci = (float(np.percentile(boot_stds, 2.5)), float(np.percentile(boot_stds, 97.5)))
                range_ci = (float(np.percentile(boot_ranges, 2.5)), float(np.percentile(boot_ranges, 97.5)))
                cv_ci = (float(np.percentile(boot_cvs, 2.5)), float(np.percentile(boot_cvs, 97.5)))

                results.append({
                    "group": str(g_key),
                    "family": family,
                    "grid_scope": scope_name,
                    "metric": m,
                    "mean_metric": mean_of_means,
                    "std": val_std,
                    "std_ci_low": std_ci[0],
                    "std_ci_high": std_ci[1],
                    "range": val_range,
                    "range_ci_low": range_ci[0],
                    "range_ci_high": range_ci[1],
                    "cv": val_cv,
                    "cv_ci_low": cv_ci[0],
                    "cv_ci_high": cv_ci[1],
                })

    return pd.DataFrame(results)

def select_by_validation(df: pd.DataFrame, family: str, ablation: str = None) -> pd.DataFrame:

    if df.empty:
        return pd.DataFrame()

    df_fam = _filter_primary_rows(df[df["loss_name"] == family], ablation=ablation, exclude_diverged=True)
    if df_fam.empty:
        return pd.DataFrame()

    if "scenario" in df_fam.columns:
        df_fam["scenario"] = df_fam["scenario"].fillna("")

    group_cols = ["benchmark", "dataset"]
    if "scenario" in df_fam.columns and df_fam["scenario"].nunique() > 1:
        group_cols.append("scenario")

    selected_rows = []
    for g_key, g_df in df_fam.groupby(group_cols, dropna=False):
        if "split_idx" in g_df.columns and g_df["split_idx"].nunique() > 1:
            pair_col = "split_idx"
        elif "seed" in g_df.columns:
            pair_col = "seed"
        else:
            pair_col = None

        g_df["val_crps_num"] = pd.to_numeric(g_df["val_crps_best"], errors="coerce")
        if g_df["val_crps_num"].isna().all():
            best_p = g_df["loss_param"].iloc[0]
            chosen_subset = g_df[g_df["loss_param"] == best_p].copy()
            chosen_subset["selected_param"] = best_p
        else:
            if pair_col is not None:
                idx = g_df.groupby(pair_col)["val_crps_num"].idxmin().dropna()
            else:
                idx = [g_df["val_crps_num"].idxmin()]
            chosen_subset = g_df.loc[idx].copy()
            chosen_subset["selected_param"] = chosen_subset["loss_param"]
        selected_rows.append(chosen_subset)

    if not selected_rows:
        return pd.DataFrame()
    return pd.concat(selected_rows, ignore_index=True)

def divergence_table(df: pd.DataFrame, ablation: str = None) -> pd.DataFrame:

    if df.empty:
        return pd.DataFrame()

    df_work = _filter_primary_rows(df, ablation=ablation, exclude_diverged=False)
    if "method" not in df_work.columns:
        df_work["method"] = df_work.apply(get_method_identifier, axis=1)

    group_cols = ["benchmark", "backbone", "method"]
    grouped = df_work.groupby(group_cols, dropna=False)

    records = []
    for (b_mark, b_bone, m_name), g_df in grouped:
        n_total = len(g_df)
        div_mask = g_df["diverged"].astype(str).str.lower().isin(["true", "1"])
        if "n_members_diverged" in g_df.columns:
            mem_div = pd.to_numeric(g_df["n_members_diverged"], errors="coerce").fillna(0) > 0
            div_mask = div_mask | mem_div

        n_div = int(np.sum(div_mask))
        rate = float((n_div / n_total) * 100.0) if n_total > 0 else 0.0

        records.append({
            "benchmark": b_mark,
            "backbone": b_bone,
            "method": m_name,
            "total_runs": n_total,
            "diverged_runs": n_div,
            "divergence_rate_pct": round(rate, 2),
        })

    return pd.DataFrame(records)
