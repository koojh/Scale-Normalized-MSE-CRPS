import hashlib
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import truncnorm
import config


def inject_outliers(y, event_frequency=0.0025, max_duration=3, mag_low=15, mag_high=25):

    y_corrupted = y.copy()
    n_steps = len(y)
    num_events = max(1, int(n_steps * event_frequency))
    event_starts = np.random.choice(n_steps - max_duration, size=num_events, replace=False)

    for start in event_starts:
        duration = np.random.randint(1, max_duration + 1)
        direction = np.random.choice([-1, 1])
        for t in range(start, start + duration):
            magnitude = np.random.uniform(mag_low, mag_high) * direction
            y_corrupted[t] += magnitude

    return y_corrupted


def generate_aleatoric_noise(true_std, n_steps, distribution='gaussian'):

    if distribution == 'gaussian':
        return np.random.normal(0, true_std, n_steps)

    elif distribution == 'laplace':
        scale_b = true_std / np.sqrt(2.0)
        return np.random.laplace(0, scale_b, n_steps)

    elif distribution == 'student_t':
        df = 3.0
        base_noise = np.random.standard_t(df, n_steps)
        scale_factor = true_std / np.sqrt(df / (df - 2.0))
        return base_noise * scale_factor

    elif distribution == 'uniform':
        bound_a = true_std * np.sqrt(3.0)
        return np.random.uniform(-bound_a, bound_a, n_steps)

    elif distribution == 'mixed':
        n_gauss = np.random.normal(0, true_std, n_steps)
        n_laplace = np.random.laplace(0, true_std / np.sqrt(2.0), n_steps)
        df = 3.0
        n_t = np.random.standard_t(df, n_steps) * (true_std / np.sqrt(df / (df - 2.0)))
        n_unif = np.random.uniform(-true_std * np.sqrt(3.0), true_std * np.sqrt(3.0), n_steps)

        choices = np.random.randint(0, 4, size=n_steps)
        return np.choose(choices, [n_gauss, n_laplace, n_t, n_unif])

    else:
        raise ValueError(f"Unknown distribution type: {distribution}")


def generate_sine_stage(n_steps=100000, save_path=None, scenario_name="Gaussian_Clean",
                        add_outliers=False, noise_distribution='gaussian', noise_scale=1.0):

    if save_path is None:
        save_path = config.PATHS["toy"]
    x = np.linspace(0, 4 * np.pi, n_steps)
    mu_x = 5.0 * np.sin(x)
    true_std = (0.5 + 0.5 * np.abs(np.sin(x / 2))) * float(noise_scale)

    np.random.seed(42)
    y_x = mu_x + generate_aleatoric_noise(true_std, n_steps, distribution=noise_distribution)

    if add_outliers:
        y_x = inject_outliers(y_x, event_frequency=0.0025, mag_low=5, mag_high=10)

    filename = f"Stage1_Sine_{scenario_name}.xlsx"
    df = pd.DataFrame({'Time': x, 'Value': y_x, 'True_Mean': mu_x, 'True_Std': true_std})
    os.makedirs(save_path, exist_ok=True)
    df.to_excel(os.path.join(save_path, filename), index=False)
    print(f"[OK] Stage 1 generated: {filename}")


def generate_garch_stage(n_steps=100000, save_path=None, scenario_name="Gaussian_Clean",
                         add_outliers=False, noise_distribution='gaussian', noise_scale=1.0):

    if save_path is None:
        save_path = config.PATHS["toy"]
    t = np.arange(n_steps)
    period = 200
    mu_t = 5.0 * np.sin(2 * np.pi * t / period)

    omega, alpha, beta = 0.1, 0.3, 0.6
    sigma2_t = np.zeros(n_steps)
    epsilon_t = np.zeros(n_steps)
    y_t = np.zeros(n_steps)

    sigma2_t[0] = omega / (1 - alpha - beta)
    np.random.seed(42)

    z_t = generate_aleatoric_noise(float(noise_scale), n_steps, distribution=noise_distribution)

    for i in range(1, n_steps):
        sigma2_t[i] = omega + alpha * (epsilon_t[i - 1]**2) + beta * sigma2_t[i - 1]
        epsilon_t[i] = np.sqrt(sigma2_t[i]) * z_t[i]
        y_t[i] = mu_t[i] + epsilon_t[i]

    if add_outliers:
        y_t = inject_outliers(y_t, event_frequency=0.0025, mag_low=5, mag_high=10)

    filename = f"Stage2_GARCH_{scenario_name}.xlsx"
    df = pd.DataFrame({'Time': t, 'Value': y_t, 'True_Mean': mu_t, 'True_Std': np.sqrt(sigma2_t) * float(noise_scale)})
    os.makedirs(save_path, exist_ok=True)
    df.to_excel(os.path.join(save_path, filename), index=False)
    print(f"[OK] Stage 2 generated: {filename}")


def generate_mackey_glass_stage(n_steps=100000, save_path=None, scenario_name="Gaussian_Clean",
                                add_outliers=False, noise_distribution='gaussian', noise_scale=1.0):

    if save_path is None:
        save_path = config.PATHS["toy"]
    beta_mg, gamma, tau, n = 0.2, 0.1, 17, 10
    x_series = np.zeros(n_steps + tau)
    x_series[:tau] = 1.2

    for t in range(tau, n_steps + tau - 1):
        x_series[t] = x_series[t - 1] + (beta_mg * x_series[t - tau] / (1 + x_series[t - tau]**n)) - gamma * x_series[t - 1]
    x_series = x_series[tau:]

    true_std = (0.1 + 0.2 * np.exp(x_series - np.mean(x_series))) * float(noise_scale)

    np.random.seed(42)
    y_t = x_series + generate_aleatoric_noise(true_std, len(x_series), distribution=noise_distribution)

    if add_outliers:
        y_t = inject_outliers(y_t, event_frequency=0.0025, mag_low=2.0, mag_high=4.0)

    filename = f"Stage3_MackeyGlass_{scenario_name}.xlsx"
    df = pd.DataFrame({'Time': np.arange(len(y_t)), 'Value': y_t, 'True_Mean': x_series, 'True_Std': true_std})
    os.makedirs(save_path, exist_ok=True)
    df.to_excel(os.path.join(save_path, filename), index=False)
    print(f"[OK] Stage 3 generated: {filename}")


def generate_truncated_stage(n_steps=100000, save_path=None, offset=0.5, noise_scale=1.0):

    if save_path is None:
        save_path = config.PATHS["toy"]
    x = np.linspace(0, 4 * np.pi, n_steps)
    mu_t = 5.0 * np.sin(x) + offset
    sigma_t = (0.5 + 0.5 * np.abs(np.sin(x / 2))) * float(noise_scale)

    b_t = mu_t / sigma_t
    frac_lt_2 = float(np.mean(b_t < 2.0))

    a_norm = (0.0 - mu_t) / sigma_t
    b_norm = np.inf

    np.random.seed(42)
    y_t = truncnorm.rvs(a_norm, b_norm, loc=mu_t, scale=sigma_t)
    true_mean = truncnorm.mean(a_norm, b_norm, loc=mu_t, scale=sigma_t)
    true_std = truncnorm.std(a_norm, b_norm, loc=mu_t, scale=sigma_t)

    filename = "Stage1_Sine_Truncated.xlsx"
    df = pd.DataFrame({
        'Time': x,
        'Value': y_t,
        'True_Mean': true_mean,
        'True_Std': true_std,
        'True_Loc': mu_t,
        'True_Scale': sigma_t,
    })
    os.makedirs(save_path, exist_ok=True)
    df.to_excel(os.path.join(save_path, filename), index=False)
    print(f"[OK] Bounded truncated stage generated: {filename} (b_t < 2 fraction: {frac_lt_2:.2%})")
    return frac_lt_2


def compute_toy_content_hash(filepath: str) -> str:

    df = pd.read_excel(filepath)
    content_bytes = df.to_csv(index=False).encode('utf-8')
    return hashlib.sha256(content_bytes).hexdigest()


def generate_e1_cell(
    mean_complexity: str = "Easy",
    hetero_ratio: str = "Moderate",
    outlier_type: str = "Clean",
    n_samples: int = 10000,
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
) -> dict:

    rng = np.random.RandomState(seed)
    x = rng.uniform(0.0, 4.0 * np.pi, size=n_samples)


    if mean_complexity == "Easy":
        mu = 5.0 * np.sin(x)
    elif mean_complexity == "Hard":
        mu = 8.0 * np.sin(x) + 4.0 * np.sin(5.0 * x) + 2.5 * np.cos(11.0 * x) + 1.5 * np.sin(17.0 * x)
    else:
        raise ValueError(f"Unknown mean_complexity: {mean_complexity}")


    if hetero_ratio == "Moderate":
        sigma = 0.3 + 0.9 * np.abs(np.sin(x / 2.0))
    elif hetero_ratio == "Wide":
        sigma = 0.15 + 2.85 * (np.sin(x / 2.0) ** 2)
    else:
        raise ValueError(f"Unknown hetero_ratio: {hetero_ratio}")


    eps = rng.randn(n_samples)
    y_clean = mu + sigma * eps


    perm = rng.permutation(n_samples)
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)

    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = np.sort(perm[n_train + n_val :])

    y_train = y_clean[train_idx].copy()


    p = 0.0
    if outlier_type in ("Outliers_1pct", "1pct"):
        p = 0.01
    elif outlier_type in ("Outliers_5pct", "5pct"):
        p = 0.05
    elif outlier_type != "Clean":
        raise ValueError(f"Unknown outlier_type: {outlier_type}")

    if p > 0.0:
        spikes = rng.rand(len(train_idx)) < p
        dirs = rng.choice([-1.0, 1.0], size=len(train_idx))
        y_train[spikes] += dirs[spikes] * 10.0 * sigma[train_idx][spikes]

    return {
        "x": x,
        "mu": mu,
        "sigma": sigma,
        "y_clean": y_clean,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "y_train": y_train,
        "cell_name": f"{mean_complexity}_{hetero_ratio}_{outlier_type}",
    }


def main():
    save_dir = sys.argv[1] if len(sys.argv) > 1 else config.PATHS["toy"]
    os.makedirs(save_dir, exist_ok=True)

    print(f"Generating toy datasets into: {save_dir}")


    generate_sine_stage(save_path=save_dir, scenario_name="Gaussian_Clean", add_outliers=False, noise_distribution='gaussian')
    generate_garch_stage(save_path=save_dir, scenario_name="Gaussian_Clean", add_outliers=False, noise_distribution='gaussian')
    generate_mackey_glass_stage(save_path=save_dir, scenario_name="Gaussian_Clean", add_outliers=False, noise_distribution='gaussian')


    generate_sine_stage(save_path=save_dir, scenario_name="Gaussian_Outliers", add_outliers=True, noise_distribution='gaussian')
    generate_garch_stage(save_path=save_dir, scenario_name="Gaussian_Outliers", add_outliers=True, noise_distribution='gaussian')
    generate_mackey_glass_stage(save_path=save_dir, scenario_name="Gaussian_Outliers", add_outliers=True, noise_distribution='gaussian')


    generate_sine_stage(save_path=save_dir, scenario_name="MixedNoise", add_outliers=False, noise_distribution='mixed')
    generate_garch_stage(save_path=save_dir, scenario_name="MixedNoise", add_outliers=False, noise_distribution='mixed')
    generate_mackey_glass_stage(save_path=save_dir, scenario_name="MixedNoise", add_outliers=False, noise_distribution='mixed')


    generate_truncated_stage(save_path=save_dir, offset=0.5)

    print("[DONE] All 10 toy datasets generated successfully.")


if __name__ == "__main__":
    main()
