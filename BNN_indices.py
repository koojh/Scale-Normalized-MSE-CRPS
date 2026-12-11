import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from scipy.special import logsumexp
import scipy.special as sp
import scipy.stats as stats
import config

_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)
_INV_SQRT_2 = 1.0 / np.sqrt(2.0)

def _fast_phi(z):
    return _INV_SQRT_2PI * np.exp(-0.5 * z * z)

def _fast_Phi(z):
    return 0.5 * (1.0 + sp.erf(z * _INV_SQRT_2))

def _fast_A(delta, s):
    z = delta / s
    return 2.0 * s * _fast_phi(z) + delta * (2.0 * _fast_Phi(z) - 1.0)

def calculate_crps_gaussian_mixture_WaitFree(y_true, mu_k, sigma_k, chunk_size=512):

    orig_shape = y_true.shape
    y_flat = np.asarray(y_true, dtype=np.float64).reshape(-1)
    K = mu_k.shape[0]
    mu_flat = np.asarray(mu_k, dtype=np.float64).reshape(K, -1)
    sig_flat = np.maximum(np.asarray(sigma_k, dtype=np.float64).reshape(K, -1), 1e-12)
    var_flat = sig_flat ** 2
    N_total = len(y_flat)

    crps_out = np.zeros(N_total, dtype=np.float64)

    for start in range(0, N_total, chunk_size):
        end = min(start + chunk_size, N_total)
        y_c = y_flat[start:end]
        mu_c = mu_flat[:, start:end]
        sig_c = sig_flat[:, start:end]
        var_c = var_flat[:, start:end]

        delta_1 = y_c[None, :] - mu_c
        A1 = _fast_A(delta_1, sig_c)
        t1 = np.mean(A1, axis=0)

        delta_2 = mu_c[:, None, :] - mu_c[None, :, :]
        s2 = np.sqrt(var_c[:, None, :] + var_c[None, :, :])
        A2 = _fast_A(delta_2, s2)
        t2 = np.sum(A2, axis=(0, 1)) / (2.0 * K * K)

        crps_out[start:end] = t1 - t2

    return crps_out.reshape(orig_shape), float(np.mean(crps_out))

def compute_ground_truth_metrics(pred_mean, pred_std, mu_true, sigma_true):

    pm = np.asarray(pred_mean, dtype=np.float64).flatten()
    ps = np.asarray(pred_std, dtype=np.float64).flatten()
    mt = np.asarray(mu_true, dtype=np.float64).flatten()
    st = np.asarray(sigma_true, dtype=np.float64).flatten()

    rmse_mu = float(np.sqrt(np.mean((pm - mt) ** 2)))

    med_sigma = np.median(st)
    hi_mask = st > med_sigma
    if np.any(hi_mask):
        rmse_mu_hinoise = float(np.sqrt(np.mean((pm[hi_mask] - mt[hi_mask]) ** 2)))
    else:
        rmse_mu_hinoise = rmse_mu

    mae_sigma = float(np.mean(np.abs(ps - st)))
    w2 = float(np.mean(np.sqrt((pm - mt) ** 2 + (ps - st) ** 2)))

    return {
        "RMSE_mu": rmse_mu,
        "RMSE_mu_hinoise": rmse_mu_hinoise,
        "MAE_sigma": mae_sigma,
        "W2": w2,
    }

def calculate_crps_exact(y_true, y_pred_samples):

    term_1 = np.mean(np.abs(y_pred_samples - y_true[None, :, :]), axis=0)

    m = y_pred_samples.shape[0]
    y_sorted = np.sort(y_pred_samples, axis=0)
    weights = (2 * np.arange(1, m + 1) - m - 1).reshape(-1, 1, 1)
    term_2 = np.sum(weights * y_sorted, axis=0) / (m**2)

    return np.mean(term_1 - term_2)

def calculate_picp_mpiw_rmse(y_true, y_pred_samples, alpha=0.95):

    lower = np.percentile(y_pred_samples, (1-alpha)/2 * 100, axis=0)
    upper = np.percentile(y_pred_samples, (1+alpha)/2 * 100, axis=0)

    inside = (y_true >= lower) & (y_true <= upper)
    picp = np.mean(inside)

    width = upper - lower
    mpiw = np.mean(width)

    rmse = np.sqrt(np.mean((y_true - np.mean(y_pred_samples, axis=0))**2))

    return picp, mpiw, rmse

def compute_calibration_error(y_true, y_samples, levels=None):

    if levels is None:
        levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)

    errors = []
    coverages = []
    for alpha in levels:
        lower_q = (1.0 - alpha) / 2.0 * 100.0
        upper_q = (1.0 + alpha) / 2.0 * 100.0
        lower = np.percentile(y_samples, lower_q, axis=0)
        upper = np.percentile(y_samples, upper_q, axis=0)
        emp_cov = np.mean((y_true >= lower) & (y_true <= upper))
        errors.append(abs(emp_cov - alpha))
        coverages.append(float(emp_cov))

    return float(np.mean(errors)), coverages

def invert_truncnormal_mixture_cdf(mu_k, sigma_k, a=0.0, quantiles=None, n_iter=60):

    if quantiles is None:
        quantiles = [0.025, 0.975]
    mu_k = np.asarray(mu_k, dtype=np.float64)
    sigma_k = np.asarray(sigma_k, dtype=np.float64)
    q_arr = np.atleast_1d(np.asarray(quantiles, dtype=np.float64))

    trailing_shape = mu_k.shape[1:]
    b_k = (mu_k - a) / sigma_k
    p_k = 0.5 * (1.0 + sp.erf(b_k / np.sqrt(2.0)))
    p_k = np.clip(p_k, 1e-12, 1.0)
    phi_neg_b_k = 1.0 - p_k

    low_base = np.full(trailing_shape, a, dtype=np.float64)
    high_base = np.maximum(a + 1.0, np.max(mu_k + 15.0 * sigma_k, axis=0))

    results = []
    for q in q_arr:
        low = np.copy(low_base)
        high = np.copy(high_base)
        for _ in range(n_iter):
            mid = 0.5 * (low + high)
            z_mid = (mid[None, ...] - mu_k) / sigma_k
            Phi_z = 0.5 * (1.0 + sp.erf(z_mid / np.sqrt(2.0)))
            F_k = np.clip((Phi_z - phi_neg_b_k) / p_k, 0.0, 1.0)
            F_mix = np.mean(F_k, axis=0)
            mask = F_mix < q
            low = np.where(mask, mid, low)
            high = np.where(mask, high, mid)
        results.append(0.5 * (low + high))

    res = np.array(results)
    if np.isscalar(quantiles):
        return res[0]
    return res

def evaluate_predictions(
    components_mu,
    components_var,
    y_true_orig,
    target_scale=1.0,
    target_mean=0.0,
    dist="normal",
    a_std=None,
    samples_per_component=config.CONFIG.get("samples_per_component", 20),
    true_std=None,
    true_mean=None,
    horizon_step="t+1",
):

    K, N, H = components_mu.shape
    if y_true_orig.ndim == 1:
        y_true_orig = y_true_orig.reshape(-1, 1)

    mu_orig = components_mu * target_scale + target_mean
    var_orig = components_var * (target_scale ** 2)
    safe_var_orig = np.maximum(var_orig, 1e-12)
    std_orig = np.sqrt(safe_var_orig)

    if dist == "normal":

        pred_mean = np.mean(mu_orig, axis=0)
        epistemic_var = np.var(mu_orig, axis=0, ddof=0)
        aleatoric_var = np.mean(safe_var_orig, axis=0)
        total_var = epistemic_var + aleatoric_var

        rmse = float(np.sqrt(np.mean((y_true_orig - pred_mean) ** 2)))

        safe_tot_var = np.maximum(total_var, 1e-12)
        nll_mm_vals = 0.5 * np.log(2.0 * np.pi * safe_tot_var) + ((y_true_orig - pred_mean) ** 2) / (2.0 * safe_tot_var)
        nll_mm = float(np.mean(nll_mm_vals))

        y_exp = y_true_orig[None, :, :]
        comp_log_lik = -0.5 * np.log(2.0 * np.pi * safe_var_orig) - ((y_exp - mu_orig) ** 2) / (2.0 * safe_var_orig)
        mix_log_lik = logsumexp(comp_log_lik, axis=0) - np.log(K)
        nll_mix = float(-np.mean(mix_log_lik))

        sample_chunks = []
        for s in range(samples_per_component):
            eps = np.random.randn(K, N, H)
            sample_chunks.append(mu_orig + std_orig * eps)
        pooled_samples = np.concatenate(sample_chunks, axis=0)

        crps = float(calculate_crps_exact(y_true_orig, pooled_samples))
        crps_cf_arr, crps_cf = calculate_crps_gaussian_mixture_WaitFree(y_true_orig, mu_orig, std_orig)
        picp, mpiw, _ = calculate_picp_mpiw_rmse(y_true_orig, pooled_samples, alpha=0.95)
        calib_err, coverage_vec = compute_calibration_error(y_true_orig, pooled_samples)
        picp_exact = picp
        mpiw_exact = mpiw

    elif dist in ("truncnormal", "truncnormal_posthoc"):

        a_orig = (a_std * target_scale + target_mean) if a_std is not None else 0.0

        mu_f64 = np.asarray(mu_orig, dtype=np.float64)
        std_f64 = np.asarray(std_orig, dtype=np.float64)
        b_k = (mu_f64 - float(a_orig)) / std_f64
        log_p_k = sp.log_ndtr(b_k)
        p_k = np.clip(np.exp(log_p_k), 1e-12, 1.0)
        log_phi_k = -0.5 * np.log(2.0 * np.pi) - 0.5 * (b_k ** 2)
        lambda_k = np.exp(log_phi_k - log_p_k)

        mu_k_trunc = mu_f64 + std_f64 * lambda_k
        var_k_trunc = np.asarray(safe_var_orig, dtype=np.float64) * np.clip(1.0 - lambda_k * (lambda_k + b_k), 1e-12, None)

        pred_mean = np.mean(mu_k_trunc, axis=0)

        aleatoric_var = np.mean(var_k_trunc, axis=0)
        epistemic_var = np.var(mu_k_trunc, axis=0, ddof=0)
        total_var = epistemic_var + aleatoric_var

        rmse = float(np.sqrt(np.mean((y_true_orig - pred_mean) ** 2)))

        safe_tot_var = np.maximum(total_var, 1e-12)
        nll_mm_vals = 0.5 * np.log(2.0 * np.pi * safe_tot_var) + ((y_true_orig - pred_mean) ** 2) / (2.0 * safe_tot_var)
        nll_mm = float(np.mean(nll_mm_vals))

        y_eval = np.maximum(y_true_orig[None, :, :], a_orig)
        comp_log_lik = (
            -0.5 * np.log(2.0 * np.pi)
            - np.log(std_orig)
            - np.log(p_k)
            - ((y_eval - mu_orig) ** 2) / (2.0 * safe_var_orig)
        )
        mix_log_lik = logsumexp(comp_log_lik, axis=0) - np.log(K)
        nll_mix = float(-np.mean(mix_log_lik))

        alpha_k = (a_orig - mu_orig) / std_orig
        sample_chunks = []
        for s in range(samples_per_component):
            samples_k = stats.truncnorm.rvs(alpha_k, np.inf, loc=mu_orig, scale=std_orig)
            sample_chunks.append(samples_k)
        pooled_samples = np.concatenate(sample_chunks, axis=0)

        crps = float(calculate_crps_exact(y_true_orig, pooled_samples))
        picp, mpiw, _ = calculate_picp_mpiw_rmse(y_true_orig, pooled_samples, alpha=0.95)
        calib_err, coverage_vec = compute_calibration_error(y_true_orig, pooled_samples)

        exact_bounds = invert_truncnormal_mixture_cdf(mu_orig, std_orig, a=a_orig, quantiles=[0.025, 0.975], n_iter=60)
        lower_95, upper_95 = exact_bounds[0], exact_bounds[1]
        picp_exact = float(np.mean((y_true_orig >= lower_95) & (y_true_orig <= upper_95)))
        mpiw_exact = float(np.mean(upper_95 - lower_95))

    else:
        raise ValueError(f"Unknown predictive distribution: {dist}")

    if true_std is not None:
        pred_aleat_std = np.sqrt(np.maximum(aleatoric_var.flatten(), 1e-12))
        true_std_flat = np.array(true_std).flatten()
        aleat_mae = float(np.mean(np.abs(pred_aleat_std - true_std_flat)))
        try:
            corr_val, _ = pearsonr(pred_aleat_std, true_std_flat)
            aleat_corr = float(corr_val) if not np.isnan(corr_val) else 0.0
        except Exception:
            aleat_corr = 0.0

        if true_mean is not None:
            gt_dict = compute_ground_truth_metrics(pred_mean, pred_aleat_std, true_mean, true_std_flat)
            rmse_mu_gt = gt_dict["RMSE_mu"]
            rmse_mu_hinoise_gt = gt_dict["RMSE_mu_hinoise"]
            mae_sigma_gt = gt_dict["MAE_sigma"]
            w2_gt = gt_dict["W2"]
        else:
            rmse_mu_gt = float("nan")
            rmse_mu_hinoise_gt = float("nan")
            mae_sigma_gt = aleat_mae
            w2_gt = float("nan")
    else:
        aleat_mae = float("nan")
        aleat_corr = float("nan")
        rmse_mu_gt = float("nan")
        rmse_mu_hinoise_gt = float("nan")
        mae_sigma_gt = float("nan")
        w2_gt = float("nan")

    if H > 1:
        picp_t1, mpiw_t1, _ = calculate_picp_mpiw_rmse(y_true_orig[:, 0:1], pooled_samples[:, :, 0:1], alpha=0.95)
    else:
        picp_t1, mpiw_t1 = picp, mpiw

    res_dict = {
        "pred_mean": pred_mean,
        "epistemic_var": epistemic_var,
        "aleatoric_var": aleatoric_var,
        "total_var": total_var,
        "RMSE": rmse,
        "RMSE_mu": rmse_mu_gt,
        "RMSE_mu_hinoise": rmse_mu_hinoise_gt,
        "MAE_sigma": mae_sigma_gt,
        "W2": w2_gt,
        "NLL_mix": nll_mix,
        "NLL_mm": nll_mm,
        "CRPS": crps,
        "PICP_95": picp,
        "MPIW_95": mpiw,
        "Calib_Err": calib_err,
        "coverage_vec": coverage_vec,
        "Aleatoric_Std_MAE": aleat_mae,
        "Aleatoric_Std_Corr": aleat_corr,
        "CRPS_mean": crps,
        "PICP_t+1": picp_t1,
        "MPIW_t+1": mpiw_t1,
        "Aleatoric_Std_MAE_t+1": aleat_mae,
        "PICP_95_exact": picp_exact,
        "MPIW_95_exact": mpiw_exact,
        "CRPS_cf": crps_cf if dist == "normal" else crps,
    }

    if H > 1:
        for h in range(H):
            h_num = h + 1
            y_h = y_true_orig[:, h:h+1]
            samples_h = pooled_samples[:, :, h:h+1]
            crps_h = float(calculate_crps_exact(y_h, samples_h))
            picp_h, mpiw_h, _ = calculate_picp_mpiw_rmse(y_h, samples_h, alpha=0.95)
            rmse_h = float(np.sqrt(np.mean((y_h - pred_mean[:, h:h+1]) ** 2)))
            res_dict[f"CRPS_h{h_num}"] = crps_h
            res_dict[f"RMSE_h{h_num}"] = rmse_h
            res_dict[f"PICP_h{h_num}"] = float(picp_h)
            res_dict[f"MPIW_h{h_num}"] = float(mpiw_h)
            if dist == "normal":
                res_dict[f"CRPS_cf_h{h_num}"] = float(np.mean(crps_cf_arr[:, h]))

    return res_dict

def check_lag_dependence_and_ace(y_true, y_pred_samples, name="Data", max_lag=3):
    print(f"\n--- [{name}] Lag-Dependence & ACE Check ---")
    ace_scores = []

    for lag in range(1, max_lag + 1):

        true_curr = y_true[:, :-lag].flatten()
        true_next = y_true[:, lag:].flatten()

        idx = np.random.choice(y_pred_samples.shape[0], min(50, y_pred_samples.shape[0]), replace=False)
        pred_sub = y_pred_samples[idx]
        pred_curr = pred_sub[:, :, :-lag].flatten()
        pred_next = pred_sub[:, :, lag:].flatten()

        if len(true_curr) > 1:
            corr_true, _ = pearsonr(true_curr, true_next)
            corr_pred, _ = pearsonr(pred_curr, pred_next)
        else:
            corr_true, corr_pred = 0, 0

        ace = abs(corr_true - corr_pred)
        ace_scores.append(ace)
        print(f"  Lag {lag}: True Corr={corr_true:.3f} | Pred Corr={corr_pred:.3f} | ACE={ace:.3f}")

    print(f"  => Mean ACE: {np.mean(ace_scores):.4f}")

def plot_bnn_test_results(y_true, y_pred_samples, title="Result", fig_nm = "fig", save_path=None):

    y_true_step0 = y_true[:, 0]
    y_pred_step0 = y_pred_samples[:, :, 0]

    mean_pred = np.mean(y_pred_step0, axis=0)
    lower = np.percentile(y_pred_step0, 2.5, axis=0)
    upper = np.percentile(y_pred_step0, 97.5, axis=0)

    plt.figure(figsize=(12, 6))
    plt.plot(y_true_step0, 'k--', label='Observed', alpha=0.7)
    plt.plot(mean_pred, 'b-', label='Predictive Mean', linewidth=1.5)
    plt.fill_between(np.arange(len(mean_pred)), lower, upper, color='blue', alpha=0.2, label='95% CI')

    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(os.path.join(save_path, f"test_results_{fig_nm}.png"))

    plt.close()

def plot_learning_curves(history, fig_nm='', save_path=None):
    plt.figure(figsize=(10, 5))
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title("Learning Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(os.path.join(save_path, f"learning_curves_{fig_nm}.png"))

    plt.close()

def plot_advanced_uncertainty(y_true, pred_mean, total_std, epist_var, aleat_var, title="Result", fig_nm = "fig", save_path=None):

    t_idx = 0
    true_t1 = y_true[:, t_idx]
    pred_t1 = pred_mean[:, t_idx]
    std_t1 = total_std[:, t_idx]
    epist_t1 = epist_var[:, t_idx]
    aleat_t1 = aleat_var[:, t_idx]
    time_steps = np.arange(len(true_t1))

    lower = pred_t1 - 1.96 * std_t1
    upper = pred_t1 + 1.96 * std_t1

    plt.figure(figsize=(14, 6))
    plt.plot(time_steps, true_t1, 'r-', label='True')
    plt.plot(time_steps, pred_t1, 'b-', label='Mean Pred')
    plt.fill_between(time_steps, lower, upper, color='blue', alpha=0.2, label='95% CI (Total Unc.)')

    outliers_idx = np.where((true_t1 < lower) | (true_t1 > upper))[0]
    num_outliers = len(outliers_idx)

    if num_outliers > 0:
        plt.scatter(time_steps[outliers_idx], true_t1[outliers_idx],
                    color='black', marker='x', s=40, zorder=5,
                    label=f'Outliers (n={num_outliers})')

    plt.title(f"{title}: 95% CI with Total Uncertainty")
    plt.legend()
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(os.path.join(save_path, f"95p_CI_{fig_nm}.png"))

    plt.close()

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.stackplot(time_steps, epist_t1, aleat_t1, labels=['Epistemic', 'Aleatoric'], colors=['#ff9999', '#66b3ff'], alpha=0.7)
    ax.set_ylabel("Variance")

    ax2 = ax.twinx()
    sq_error = (true_t1 - pred_t1)**2
    ax2.plot(time_steps, sq_error, 'k--', label='Squared Error')
    ax2.set_ylabel("Squared Error")

    plt.title(f"{title}: Uncertainty Decomposition vs Error")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc='upper left')
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(os.path.join(save_path, f"Uncertainty_vs_Error_{fig_nm}.png"))

    plt.close()

def save_metrics_to_excel(metrics_list, save_path, filename="BNN_Evaluation_Summary.xlsx", max_file_bytes=None):

    import os
    import pandas as pd
    import BNN_results

    full_path = os.path.join(save_path, filename)
    df_new = pd.DataFrame(metrics_list)

    if BNN_results.list_sharded_files(full_path):
        df_existing = BNN_results.read_sharded_excel(full_path)
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_combined = df_new

    written = BNN_results.save_sharded_excel(df_combined, full_path, max_file_bytes=max_file_bytes, index=False)
    print(f"✅ Metrics saved to {', '.join(written)}")

def save_metrics_to_csv(metrics_list, save_path, filename="BNN_Evaluation_Summary.csv", max_file_bytes=None):

    import os
    import pandas as pd
    import BNN_results

    full_path = os.path.join(save_path, filename)
    df_new = pd.DataFrame(metrics_list)

    if BNN_results.sharded_csv_exists(full_path):
        df_existing = BNN_results.read_sharded_csv(full_path)
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_combined = df_new

    written = BNN_results.save_sharded_dataframe_csv(df_combined, full_path, max_file_bytes=max_file_bytes, index=False)
    print(f"✅ Metrics saved to {', '.join(written)}")

def _build_horizon_sheet_df(y_true, pred_mean, total_std, epist_var, aleat_var, t_idx, dates=None):

    import pandas as pd
    time_col_data = dates[:, t_idx] if dates is not None else np.arange(len(y_true))
    time_col_name = 'ymdhm' if dates is not None else 'Time_Step'
    return pd.DataFrame({
        time_col_name: time_col_data,
        'Ground_Truth': y_true[:, t_idx],
        'Predictive_Mean': pred_mean[:, t_idx],
        'Epistemic_Variance': epist_var[:, t_idx],
        'Aleatoric_Variance': aleat_var[:, t_idx],
        'Total_Std_Dev': total_std[:, t_idx],
        'Lower_95_CI': pred_mean[:, t_idx] - 1.96 * total_std[:, t_idx],
        'Upper_95_CI': pred_mean[:, t_idx] + 1.96 * total_std[:, t_idx],
    })

def save_uncertainty_to_excel_all_horizons(y_true, pred_mean, total_std, epist_var, aleat_var, save_path, filename="Uncertainty_Details.xlsx", dates=None, max_file_bytes=None):

    import os
    import pandas as pd
    import BNN_results

    full_path = os.path.join(save_path, filename)
    limit = BNN_results.get_max_output_bytes(max_file_bytes)
    os.makedirs(save_path, exist_ok=True)
    BNN_results.remove_sharded_files(full_path, keep_part0=False)

    if y_true.ndim == 1:
        horizon_length = 1
        y_true = y_true.reshape(-1, 1)
        pred_mean = pred_mean.reshape(-1, 1)
        total_std = total_std.reshape(-1, 1)
        epist_var = epist_var.reshape(-1, 1)
        aleat_var = aleat_var.reshape(-1, 1)
        if dates is not None and dates.ndim == 1:
            dates = dates.reshape(-1, 1)
    else:
        horizon_length = y_true.shape[1]

    sheet_dfs = [
        (f't+{t_idx + 1}', _build_horizon_sheet_df(y_true, pred_mean, total_std, epist_var, aleat_var, t_idx, dates=dates))
        for t_idx in range(horizon_length)
    ]

    with pd.ExcelWriter(full_path, engine='openpyxl') as writer:
        for sheet_name, df in sheet_dfs:
            df.to_excel(writer, sheet_name=sheet_name, index=False)

    if len(sheet_dfs) <= 1 or os.path.getsize(full_path) <= limit:
        print(f"✅ Detailed uncertainty data saved to {full_path}")
        return

    os.remove(full_path)
    written = []
    part_idx = 1
    idx = 0
    while idx < len(sheet_dfs):
        end = len(sheet_dfs)
        while True:
            out_path = BNN_results.shard_path(full_path, part_idx)
            with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
                for sheet_name, df in sheet_dfs[idx:end]:
                    df.to_excel(writer, sheet_name=sheet_name, index=False)
            if os.path.getsize(out_path) <= limit or (end - idx) <= 1:
                break
            end = idx + max(1, (end - idx) // 2)
        written.append(out_path)
        idx = end
        part_idx += 1

    print(f"✅ Detailed uncertainty data saved to {', '.join(written)}")

def plot_detailed_uncertainty(true_mean, pred_mean, epist_var, aleat_var, title="Result", fig_nm="fig", save_path=None):

    true_1d = np.array(true_mean)
    pred_1d = np.array(pred_mean)
    epist_var_1d = np.array(epist_var)
    aleat_var_1d = np.array(aleat_var)

    if true_1d.ndim > 1: true_1d = true_1d[:, 0]
    if pred_1d.ndim > 1: pred_1d = pred_1d[:, 0]
    if epist_var_1d.ndim > 1: epist_var_1d = epist_var_1d[:, 0]
    if aleat_var_1d.ndim > 1: aleat_var_1d = aleat_var_1d[:, 0]

    true_1d = true_1d.flatten()
    pred_1d = pred_1d.flatten()
    epist_var_1d = epist_var_1d.flatten()
    aleat_var_1d = aleat_var_1d.flatten()

    epist_std = np.sqrt(epist_var_1d)
    total_std = np.sqrt(epist_var_1d + aleat_var_1d)

    time_steps = np.arange(len(true_1d))

    plt.figure(figsize=(14, 7))

    plt.fill_between(time_steps,
                     pred_1d - 1.96 * total_std,
                     pred_1d + 1.96 * total_std,
                     color='orange', alpha=0.3, label='95% CI (Total Unc. / Aleat + Epist)')

    plt.fill_between(time_steps,
                     pred_1d - 1.96 * epist_std,
                     pred_1d + 1.96 * epist_std,
                     color='blue', alpha=0.5, label='95% CI (Epistemic Unc. Only)')

    plt.plot(time_steps, true_1d, 'k--', label='Ground Truth (Pure Sine)', linewidth=2, zorder=4)
    plt.plot(time_steps, pred_1d, 'b-', label='Predictive Mean', linewidth=1.5, zorder=5)

    plt.title(f"{title}: Epistemic vs Total Uncertainty")
    plt.xlabel("Time Step (x)")
    plt.ylabel("Value (y)")
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(os.path.join(save_path, f"Detailed_Uncertainty_{fig_nm}.png"), dpi=300)
    plt.close()
