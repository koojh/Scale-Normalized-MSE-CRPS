import copy
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import config

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

def get_device(device_str="auto"):

    if device_str == "auto":
        return DEVICE
    if device_str == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_str == "mps":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device("cpu")

class BNN_MultiStep(nn.Module):

    def __init__(self, input_dim, hidden_units, dropout_rate, horizon, activation_fn=nn.ReLU, n_hidden_layers=None):
        super(BNN_MultiStep, self).__init__()
        if isinstance(hidden_units, int):
            layers_count = n_hidden_layers if n_hidden_layers is not None else 2
            hidden_units = [hidden_units] * layers_count
        elif n_hidden_layers is not None and len(hidden_units) == 1:
            hidden_units = hidden_units * n_hidden_layers

        layers = []
        in_features = input_dim
        for units in hidden_units:
            layers.append(nn.Linear(in_features, units))
            layers.append(activation_fn())
            layers.append(nn.Dropout(dropout_rate))
            in_features = units

        self.features = nn.Sequential(*layers)
        self.horizon = horizon

        self.mean_head = nn.Linear(in_features, horizon)
        self.logvar_head = nn.Linear(in_features, horizon)
        self.is_faithful = False

    def _forward_with_features(self, x, detach_logvar=False):
        features = self.features(x)
        mean = self.mean_head(features)
        lv_features = features.detach() if detach_logvar else features
        log_var = self.logvar_head(lv_features)
        return mean, log_var

    def forward(self, x):
        return self._forward_with_features(
            x, detach_logvar=bool(getattr(self, "is_faithful", False))
        )

    def forward_faithful(self, x):

        return self._forward_with_features(x, detach_logvar=True)

class SeriesDecomposition(nn.Module):

    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.pad = (self.kernel_size - 1) // 2
        self.avg_pool = nn.AvgPool1d(kernel_size=self.kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor):
        front = x[:, :1, :].repeat(1, self.pad, 1)
        end = x[:, -1:, :].repeat(1, self.pad, 1)
        x_pad = torch.cat([front, x, end], dim=1)
        trend = self.avg_pool(x_pad.permute(0, 2, 1)).permute(0, 2, 1)
        seasonal = x - trend
        return seasonal, trend

class DLinear_MultiStep(nn.Module):

    def __init__(
        self,
        input_dim: int = 672,
        seq_len: int = 96,
        n_channels: int = 7,
        target_channel: int = 6,
        horizon: int = 24,
        kernel_size: int = 25,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        if input_dim != seq_len * n_channels:
            raise ValueError(
                f"Expected input_dim == seq_len * n_channels ({seq_len * n_channels}), got {input_dim}"
            )
        self.seq_len = int(seq_len)
        self.n_channels = int(n_channels)
        self.target_channel = int(target_channel)
        self.horizon = int(horizon)
        self.decomp = SeriesDecomposition(kernel_size=kernel_size)
        self.dropout = nn.Dropout(dropout_rate)
        feat_dim = 2 * self.seq_len
        self.mean_head = nn.Linear(feat_dim, self.horizon)
        self.logvar_head = nn.Linear(feat_dim, self.horizon)
        self.is_faithful = False

    def _extract_decomp_features(self, x: torch.Tensor) -> torch.Tensor:
        x_seq = x.view(x.shape[0], self.seq_len, self.n_channels)
        x_target = x_seq[:, :, self.target_channel : self.target_channel + 1]
        seasonal, trend = self.decomp(x_target)
        s_target = seasonal.squeeze(-1)
        t_target = trend.squeeze(-1)
        return self.dropout(torch.cat([s_target, t_target], dim=-1))

    def _forward_with_features(self, x: torch.Tensor, detach_logvar: bool = False):
        features = self._extract_decomp_features(x)
        mean = self.mean_head(features)
        lv_features = features.detach() if detach_logvar else features
        log_var = self.logvar_head(lv_features)
        return mean, log_var

    def forward(self, x: torch.Tensor):
        return self._forward_with_features(
            x, detach_logvar=bool(getattr(self, "is_faithful", False))
        )

    def forward_faithful(self, x: torch.Tensor):

        return self._forward_with_features(x, detach_logvar=True)

def heteroscedastic_loss(true, mean, log_var):

    log_var_clamped = torch.clamp(log_var, min=-15.0, max=15.0)
    precision = torch.exp(-log_var_clamped)
    loss = 0.5 * precision * (true - mean)**2 + 0.5 * log_var_clamped + 0.5 * math.log(2 * math.pi)
    return torch.mean(loss)

def gaussian_crps_loss(true, mean, log_var):

    log_var_clamped = torch.clamp(log_var, min=-15.0, max=15.0)
    std = torch.exp(0.5 * log_var_clamped)
    z = (true - mean) / std

    pdf = (1.0 / math.sqrt(2.0 * math.pi)) * torch.exp(-0.5 * z**2)
    cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))

    crps = std * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - (1.0 / math.sqrt(math.pi)))
    return torch.mean(crps)

def hybrid_mse_crps_loss(true, mean, log_var, lambda_param=0.5):

    mse = torch.mean((true - mean)**2)
    crps = gaussian_crps_loss(true, mean, log_var)
    return (1.0 - lambda_param) * mse + lambda_param * crps

def hybrid_mae_crps_loss(true, mean, log_var, lambda_param=0.5):

    mae = torch.mean(torch.abs(true - mean))
    crps = gaussian_crps_loss(true, mean, log_var)
    return (1.0 - lambda_param) * mae + lambda_param * crps

def hybrid_rmse_loss(true, mean, log_var, lambda_param=0.5, eps=1e-8):

    rmse = torch.sqrt(torch.mean((true - mean) ** 2) + eps)
    crps = gaussian_crps_loss(true, mean, log_var)
    return (1.0 - lambda_param) * rmse + lambda_param * crps

def beta_nll_loss(true, mean, log_var, beta=0.5):

    log_var_clamped = torch.clamp(log_var, min=-15.0, max=15.0)
    variance = torch.exp(log_var_clamped)
    nll = 0.5 * (torch.exp(-log_var_clamped) * (true - mean)**2 + log_var_clamped + math.log(2 * math.pi))
    weight = variance.detach() ** beta
    return torch.mean(nll * weight)

def mse_only_loss(true, mean, log_var):

    mse = torch.mean((true - mean)**2)
    var_penalty = 0.1 * torch.mean(log_var**2)
    return mse + var_penalty

def faithful_loss(true, mean, log_var):

    mse = torch.mean((true - mean)**2)
    log_var_clamped = torch.clamp(log_var, min=-15.0, max=15.0)
    precision = torch.exp(-log_var_clamped)
    res_sq = (true - mean.detach())**2
    nll_var = 0.5 * precision * res_sq + 0.5 * log_var_clamped + 0.5 * math.log(2 * math.pi)
    return mse + torch.mean(nll_var)

def mse_nll_loss(true, mean, log_var, lambda_param=0.5):

    mse = torch.mean((true - mean)**2)
    nll = heteroscedastic_loss(true, mean, log_var)
    return (1.0 - lambda_param) * mse + lambda_param * nll

def standardize_bound(a: float, y_mean: float, y_std: float) -> float:

    return float((a - y_mean) / y_std)

def truncated_crps_loss(true, mean, log_var, a=0.0, b_min=-5.0):

    input_dtype = true.dtype
    compute_dtype = torch.float32 if true.device.type == "mps" else torch.float64
    y = true.to(compute_dtype)
    mu = mean.to(compute_dtype)
    lv = log_var.to(compute_dtype)
    a_t = torch.as_tensor(a, dtype=compute_dtype, device=y.device)

    lv_clamped = torch.clamp(lv, min=-15.0, max=15.0)
    sigma = torch.exp(0.5 * lv_clamped)

    b_raw = (mu - a_t) / sigma
    if b_min is not None:
        b = b_min + F.softplus(b_raw - b_min)
    else:
        b = b_raw

    p = 0.5 * (1.0 + torch.erf(b / math.sqrt(2.0)))
    p = torch.clamp(p, min=1e-12, max=1.0)

    z = (y - mu) / sigma
    phi_z = (1.0 / math.sqrt(2.0 * math.pi)) * torch.exp(-0.5 * z**2)
    Phi_z = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))

    Phi_sqrt2_b = 0.5 * (1.0 + torch.erf(b))
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)

    crps_ge = (sigma / (p**2)) * (
        z * p * (2.0 * Phi_z + p - 2.0)
        + 2.0 * phi_z * p
        - inv_sqrt_pi * Phi_sqrt2_b
    )

    phi_b = (1.0 / math.sqrt(2.0 * math.pi)) * torch.exp(-0.5 * b**2)
    crps_a = (sigma / (p**2)) * (
        b * (p**2)
        + 2.0 * phi_b * p
        - inv_sqrt_pi * Phi_sqrt2_b
    )
    crps_lt = (a_t - y) + crps_a

    crps = torch.where(y >= a_t, crps_ge, crps_lt)
    return torch.mean(crps).to(input_dtype)

def hybrid_truncated_crps_loss(true, mean, log_var, lambda_param=0.5, a=0.0, b_min=-5.0):

    input_dtype = true.dtype
    mse = torch.mean((true - mean)**2)
    tcrps = truncated_crps_loss(true, mean, log_var, a=a, b_min=b_min)
    return ((1.0 - lambda_param) * mse + lambda_param * tcrps).to(input_dtype)

def hybrid_truncated_crps_tmean_loss(true, mean, log_var, lambda_param=0.5, a=0.0, b_min=-5.0):

    input_dtype = true.dtype
    compute_dtype = torch.float32 if true.device.type == "mps" else torch.float64
    y = true.to(compute_dtype)
    mu = mean.to(compute_dtype)
    lv = log_var.to(compute_dtype)
    a_t = torch.as_tensor(a, dtype=compute_dtype, device=y.device)

    lv_clamped = torch.clamp(lv, min=-15.0, max=15.0)
    sigma = torch.exp(0.5 * lv_clamped)

    b_raw = (mu - a_t) / sigma
    b = b_min + F.softplus(b_raw - b_min) if b_min is not None else b_raw
    p = 0.5 * (1.0 + torch.erf(b / math.sqrt(2.0)))
    p = torch.clamp(p, min=1e-12, max=1.0)
    phi_b = (1.0 / math.sqrt(2.0 * math.pi)) * torch.exp(-0.5 * b**2)
    mu_trunc = mu + sigma * (phi_b / p)

    mse_tmean = torch.mean((y - mu_trunc)**2)
    tcrps = truncated_crps_loss(true, mean, log_var, a=a, b_min=b_min)
    return ((1.0 - lambda_param) * mse_tmean + lambda_param * tcrps).to(input_dtype)

def get_loss_function(loss_name, lambda_param=0.5, beta_nll_param=0.5, **kwargs):

    a = kwargs.get('a', 0.0)
    b_min = kwargs.get('b_min', config.CONFIG.get('tcrps_b_min', -5.0))
    if loss_name == 'nll':
        return lambda t, m, l: heteroscedastic_loss(t, m, l)
    elif loss_name == 'crps':
        return lambda t, m, l: gaussian_crps_loss(t, m, l)
    elif loss_name in ('hybrid', 'hybrid_mse'):
        lam = kwargs.get('lam', lambda_param)
        if kwargs.get('mean_loss', 'mse') == 'mae':
            return lambda t, m, l: hybrid_mae_crps_loss(t, m, l, lambda_param=lam)
        return lambda t, m, l: hybrid_mse_crps_loss(t, m, l, lambda_param=lam)
    elif loss_name == 'hybrid_mae':
        lam = kwargs.get('lam', lambda_param)
        return lambda t, m, l: hybrid_mae_crps_loss(t, m, l, lambda_param=lam)
    elif loss_name == 'beta_nll':
        beta = kwargs.get('beta', beta_nll_param)
        return lambda t, m, l: beta_nll_loss(t, m, l, beta=beta)
    elif loss_name == 'mse_only':
        return lambda t, m, l: mse_only_loss(t, m, l)
    elif loss_name == 'faithful':
        return lambda t, m, l: faithful_loss(t, m, l)
    elif loss_name == 'mse_nll':
        lam = kwargs.get('lam', lambda_param)
        return lambda t, m, l: mse_nll_loss(t, m, l, lambda_param=lam)
    elif loss_name in ('hybrid_norm', 'hybrid_norm_ep1'):
        lam = kwargs.get('lam', lambda_param)
        stabilize_ep1 = (loss_name == 'hybrid_norm_ep1')

        class NormalizedHybrid:

            def __init__(self, lam_val, use_ep1=False):
                self.lam = lam_val
                self.use_ep1 = use_ep1
                self.mse0 = None
                self.crps0 = None
                self._calibrating = use_ep1
                self._ep1_mse_sum = 0.0
                self._ep1_crps_sum = 0.0
                self._ep1_batches = 0

            def finalize_epoch1(self):
                if self.use_ep1 and self._ep1_batches > 0:
                    self.mse0 = max(self._ep1_mse_sum / self._ep1_batches, 1e-6)
                    self.crps0 = max(self._ep1_crps_sum / self._ep1_batches, 1e-6)
                    self._calibrating = False

            def __call__(self, t, m, l):
                mse = F.mse_loss(m, t)
                crps = gaussian_crps_loss(t, m, l)
                mse_val = float(mse.detach().item())
                crps_val = float(crps.detach().item())
                if not self.use_ep1:
                    if self.mse0 is None:
                        self.mse0 = max(mse_val, 1e-6)
                        self.crps0 = max(crps_val, 1e-6)
                    mse_denom, crps_denom = self.mse0, self.crps0
                elif self._calibrating:
                    if math.isfinite(mse_val) and math.isfinite(crps_val):
                        self._ep1_mse_sum += mse_val
                        self._ep1_crps_sum += crps_val
                        self._ep1_batches += 1
                    n = max(1, self._ep1_batches)
                    mse_denom = max(self._ep1_mse_sum / n, 1e-6)
                    crps_denom = max(self._ep1_crps_sum / n, 1e-6)
                else:
                    mse_denom, crps_denom = self.mse0, self.crps0
                return (1.0 - self.lam) * (mse / mse_denom) + self.lam * (crps / crps_denom)

        return NormalizedHybrid(lam, use_ep1=stabilize_ep1)
    elif loss_name == 'hybrid_rmse':
        lam = kwargs.get('lam', lambda_param)
        return lambda t, m, l: hybrid_rmse_loss(t, m, l, lambda_param=lam)
    elif loss_name == 'tcrps':
        return lambda t, m, l: truncated_crps_loss(t, m, l, a=a, b_min=b_min)
    elif loss_name == 'hybrid_tcrps':
        lam = kwargs.get('lam', lambda_param)
        return lambda t, m, l: hybrid_truncated_crps_loss(t, m, l, lambda_param=lam, a=a, b_min=b_min)
    elif loss_name == 'hybrid_tcrps_tmean':
        lam = kwargs.get('lam', lambda_param)
        return lambda t, m, l: hybrid_truncated_crps_tmean_loss(t, m, l, lambda_param=lam, a=a, b_min=b_min)
    else:
        raise ValueError(f"Unknown loss name: {loss_name}")

def get_activation(name):

    activations = {
        'relu': nn.ReLU,
        'tanh': nn.Tanh,
        'sigmoid': nn.Sigmoid,
    }
    if name not in activations:
        raise ValueError(f"Unknown activation: {name}")
    return activations[name]

def create_loader(X, y, batch_size, device=DEVICE, shuffle=True):

    if len(X) == 0:
        return None
    X_tensor = torch.as_tensor(X, dtype=torch.float32, device=device)
    y_tensor = torch.as_tensor(y, dtype=torch.float32, device=device)
    dataset = TensorDataset(X_tensor, y_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

EARLY_STOP_PATIENCE = config.CONFIG.get("early_stop_patience", 30)
SWITCH_PATIENCE = config.CONFIG.get("switch_patience", 15)
SWITCH_MIN_EPOCHS = config.CONFIG.get("switch_min_epochs", 20)
SWITCH_MAX_EPOCHS = config.CONFIG.get("switch_max_epochs", 100)
SWITCH_REL_DELTA = config.CONFIG.get("switch_rel_delta", 0.001)

class PlateauSwitch:

    def __init__(self, patience=SWITCH_PATIENCE, min_epochs=SWITCH_MIN_EPOCHS,
                 max_epochs=SWITCH_MAX_EPOCHS, rel_delta=SWITCH_REL_DELTA,
                 fixed_switch_epoch=None):
        self.patience = patience
        self.min_epochs = min_epochs
        self.max_epochs = max_epochs
        self.rel_delta = rel_delta
        self.fixed_switch_epoch = fixed_switch_epoch
        self.best_loss = float('inf')
        self.counter = 0
        self.epoch = 0
        self.reason = None
        self.best_state_dict = None

    def __call__(self, val_loss, model):
        self.epoch += 1

        if val_loss < self.best_loss - abs(self.best_loss) * self.rel_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_state_dict = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1

        if self.fixed_switch_epoch is not None:
            if self.epoch >= self.fixed_switch_epoch:
                self.reason = 'fixed_switch'
                return True
            return False

        if self.epoch >= self.max_epochs:
            self.reason = 'max_epochs'
            return True
        if self.epoch >= self.min_epochs and self.counter >= self.patience:
            self.reason = 'plateau'
            return True
        return False

    def restore_best(self, model):

        if self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict)

class EarlyStopping:

    def __init__(self, patience=EARLY_STOP_PATIENCE, min_delta=0.001, warmup=30):
        self.patience = patience
        self.min_delta = min_delta
        self.warmup = warmup
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False
        self.current_epoch = 0
        self.best_epoch = 0
        self.best_state_dict = None

    def __call__(self, val_loss, model):
        self.current_epoch += 1

        if self.current_epoch <= self.warmup:
            return

        if self.best_loss == float('inf'):
            self.best_loss = val_loss
            self.best_epoch = self.current_epoch
            self.counter = 0
            self.best_state_dict = copy.deepcopy(model.state_dict())
            return

        delta = max(1e-5, abs(self.best_loss) * self.min_delta)
        if val_loss < self.best_loss - delta:
            self.best_loss = val_loss
            self.best_epoch = self.current_epoch
            self.counter = 0
            self.best_state_dict = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

    def restore_best(self, model):

        if self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict)

def train_one_epoch(model, loader, optimizer, loss_fn, track_diagnostics=True):

    model.train()
    total_loss = 0.0
    grad_norm_mu_list = []
    grad_norm_logvar_list = []
    sigma_min_list = []
    sigma_mean_list = []
    n_batches = 0

    for X_b, y_b in loader:
        optimizer.zero_grad()
        mean, log_var = model(X_b)

        if track_diagnostics:
            mean.retain_grad()
            log_var.retain_grad()

        loss = loss_fn(y_b, mean, log_var)

        if torch.isnan(loss) or torch.isinf(loss):
            return {
                "loss": float("nan"),
                "grad_norm_mu": float("nan"),
                "grad_norm_logvar": float("nan"),
                "sigma_mean": float("nan"),
                "sigma_min": float("nan"),
                "diverged": True,
            }

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

        if track_diagnostics:
            with torch.no_grad():
                g_mu = torch.norm(mean.grad).item() if mean.grad is not None else 0.0
                g_lv = torch.norm(log_var.grad).item() if log_var.grad is not None else 0.0
                grad_norm_mu_list.append(g_mu)
                grad_norm_logvar_list.append(g_lv)

                sig = torch.exp(0.5 * torch.clamp(log_var, min=-15.0, max=15.0))
                sigma_min_list.append(torch.min(sig).item())
                sigma_mean_list.append(torch.mean(sig).item())

    avg_loss = total_loss / max(1, n_batches)
    return {
        "loss": avg_loss,
        "grad_norm_mu": np.mean(grad_norm_mu_list) if grad_norm_mu_list else 0.0,
        "grad_norm_logvar": np.mean(grad_norm_logvar_list) if grad_norm_logvar_list else 0.0,
        "sigma_mean": np.mean(sigma_mean_list) if sigma_mean_list else 0.0,
        "sigma_min": np.min(sigma_min_list) if sigma_min_list else 0.0,
        "diverged": False,
    }

def validate(model, loader, loss_fn, track_components=True):

    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    total_crps = 0.0
    total_nll = 0.0
    n_batches = 0

    with torch.no_grad():
        for X_b, y_b in loader:
            mean, log_var = model(X_b)
            loss = loss_fn(y_b, mean, log_var)

            if torch.isnan(loss) or torch.isinf(loss):
                return {
                    "val_loss": float("nan"),
                    "val_mse": float("nan"),
                    "val_crps": float("nan"),
                    "val_nll": float("nan"),
                    "diverged": True,
                }

            total_loss += loss.item()

            if track_components:
                mse = torch.mean((y_b - mean)**2).item()
                crps = gaussian_crps_loss(y_b, mean, log_var).item()
                nll = heteroscedastic_loss(y_b, mean, log_var).item()
                total_mse += mse
                total_crps += crps
                total_nll += nll

            n_batches += 1

    denom = max(1, n_batches)
    return {
        "val_loss": total_loss / denom,
        "val_mse": total_mse / denom if track_components else 0.0,
        "val_crps": total_crps / denom if track_components else 0.0,
        "val_nll": total_nll / denom if track_components else 0.0,
        "diverged": False,
    }

def train_model(
    model,
    train_loader,
    val_loader,
    loss_cfg,
    lr=config.CONFIG.get("lr", 1e-4),
    weight_decay=config.CONFIG.get("weight_decay", 7e-6),
    max_epochs=config.CONFIG.get("max_epochs", 3000),
    curve_callback=None,
    es_metric="own",
    device=DEVICE,
):

    t_start = time.time()
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    loss_name = loss_cfg.get("name", "nll")
    if loss_name == "faithful":
        model.is_faithful = True
    else:
        model.is_faithful = False
    is_two_stage = loss_cfg.get("is_two_stage", False) or loss_name.startswith("two_stage")

    total_epochs = 0
    switch_epoch = None
    diverged = False
    val_loss_best = float("nan")
    val_crps_best = float("nan")
    best_epoch = 0

    if is_two_stage:
        stage1_loss_fn = get_loss_function("mse_only")
        stage2_name = loss_name.replace("two_stage_", "")
        stage2_loss_fn = get_loss_function(stage2_name, lambda_param=loss_cfg.get("lam", 0.5), beta_nll_param=loss_cfg.get("beta", 0.5), **loss_cfg)
        two_stage_variant = loss_cfg.get("two_stage_variant", "plateau")
        two_stage_ratio = float(loss_cfg.get("two_stage_ratio", 0.5))

        if two_stage_variant == "sigmoid_ramp":
            ramp_epochs = max(2, min(max_epochs, SWITCH_MAX_EPOCHS))
            early_stop = EarlyStopping(patience=EARLY_STOP_PATIENCE, warmup=min(30, ramp_epochs // 2))

            for ep in range(1, max_epochs + 1):
                total_epochs += 1
                alpha = 1.0 / (1.0 + math.exp(-10.0 * (ep / float(ramp_epochs) - 0.5)))
                if switch_epoch is None and alpha >= 0.5:
                    switch_epoch = ep

                def blended_loss_fn(t, m, l, a_val=alpha):
                    return (1.0 - a_val) * stage1_loss_fn(t, m, l) + a_val * stage2_loss_fn(t, m, l)

                diag = train_one_epoch(model, train_loader, optimizer, blended_loss_fn)
                if ep == 1 and hasattr(stage2_loss_fn, "finalize_epoch1"):
                    stage2_loss_fn.finalize_epoch1()
                val_diag = validate(model, val_loader, blended_loss_fn)

                if diag["diverged"] or val_diag["diverged"]:
                    diverged = True
                    break

                if curve_callback is not None:
                    curve_callback({
                        "epoch": total_epochs,
                        "stage": 1 if alpha < 0.5 else 2,
                        "train_loss": diag["loss"],
                        "val_loss_own": val_diag["val_loss"],
                        "val_mse": val_diag["val_mse"],
                        "val_crps": val_diag["val_crps"],
                        "val_nll": val_diag["val_nll"],
                        "sigma_mean": diag["sigma_mean"],
                        "sigma_min": diag["sigma_min"],
                        "grad_norm_mu": diag["grad_norm_mu"],
                        "grad_norm_logvar": diag["grad_norm_logvar"],
                        "lr": lr,
                    })

                es_val = val_diag["val_crps"] if es_metric == "crps" else val_diag["val_loss"]
                early_stop(es_val, model)
                if early_stop.early_stop:
                    break

            if switch_epoch is None:
                switch_epoch = ramp_epochs // 2
            best_epoch = early_stop.best_epoch
            early_stop.restore_best(model)
            val_loss_best = early_stop.best_loss
            final_val = validate(model, val_loader, stage2_loss_fn)
            val_crps_best = final_val["val_crps"]

        else:
            fixed_switch = loss_cfg.get("fixed_switch_epoch", None)
            plateau_switch = PlateauSwitch(
                patience=SWITCH_PATIENCE,
                min_epochs=SWITCH_MIN_EPOCHS,
                max_epochs=SWITCH_MAX_EPOCHS,
                fixed_switch_epoch=fixed_switch
            )
            max_s1_epochs = min(max_epochs, fixed_switch if fixed_switch is not None else plateau_switch.max_epochs)
            fixed_s1_target = max(1, int(max_s1_epochs * two_stage_ratio)) if two_stage_variant == "fixed_ratio" else None

            for ep in range(1, max_s1_epochs + 1):
                total_epochs += 1
                diag = train_one_epoch(model, train_loader, optimizer, stage1_loss_fn)
                val_diag = validate(model, val_loader, stage1_loss_fn)

                if diag["diverged"] or val_diag["diverged"]:
                    diverged = True
                    break

                if curve_callback is not None:
                    curve_callback({
                        "epoch": total_epochs,
                        "stage": 1,
                        "train_loss": diag["loss"],
                        "val_loss_own": val_diag["val_loss"],
                        "val_mse": val_diag["val_mse"],
                        "val_crps": val_diag["val_crps"],
                        "val_nll": val_diag["val_nll"],
                        "sigma_mean": diag["sigma_mean"],
                        "sigma_min": diag["sigma_min"],
                        "grad_norm_mu": diag["grad_norm_mu"],
                        "grad_norm_logvar": diag["grad_norm_logvar"],
                        "lr": lr,
                    })

                should_switch = False
                if two_stage_variant == "fixed_ratio":
                    should_switch = (ep >= fixed_s1_target)
                else:
                    should_switch = plateau_switch(val_diag["val_loss"], model) or (ep == max_s1_epochs)

                if should_switch:
                    switch_epoch = ep
                    if two_stage_variant == "plateau":
                        plateau_switch.restore_best(model)
                    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
                    break

            if not diverged:

                early_stop = EarlyStopping(patience=EARLY_STOP_PATIENCE, warmup=10)
                max_s2_epochs = max_epochs

                for ep in range(1, max_s2_epochs + 1):
                    total_epochs += 1
                    diag = train_one_epoch(model, train_loader, optimizer, stage2_loss_fn)
                    if ep == 1 and hasattr(stage2_loss_fn, "finalize_epoch1"):
                        stage2_loss_fn.finalize_epoch1()
                    val_diag = validate(model, val_loader, stage2_loss_fn)

                    if diag["diverged"] or val_diag["diverged"]:
                        diverged = True
                        break

                    if curve_callback is not None:
                        curve_callback({
                            "epoch": total_epochs,
                            "stage": 2,
                            "train_loss": diag["loss"],
                            "val_loss_own": val_diag["val_loss"],
                            "val_mse": val_diag["val_mse"],
                            "val_crps": val_diag["val_crps"],
                            "val_nll": val_diag["val_nll"],
                            "sigma_mean": diag["sigma_mean"],
                            "sigma_min": diag["sigma_min"],
                            "grad_norm_mu": diag["grad_norm_mu"],
                            "grad_norm_logvar": diag["grad_norm_logvar"],
                            "lr": lr,
                        })

                    es_val = val_diag["val_crps"] if es_metric == "crps" else val_diag["val_loss"]
                    early_stop(es_val, model)
                    if early_stop.early_stop:
                        break

                best_epoch = (switch_epoch or 0) + early_stop.best_epoch
                early_stop.restore_best(model)
                val_loss_best = early_stop.best_loss
                final_val = validate(model, val_loader, stage2_loss_fn)
                val_crps_best = final_val["val_crps"]
    else:

        loss_fn = get_loss_function(loss_name, lambda_param=loss_cfg.get("lam", 0.5), beta_nll_param=loss_cfg.get("beta", 0.5), **loss_cfg)
        early_stop = EarlyStopping(patience=EARLY_STOP_PATIENCE, warmup=min(30, max_epochs // 2))

        for ep in range(1, max_epochs + 1):
            total_epochs += 1
            diag = train_one_epoch(model, train_loader, optimizer, loss_fn)
            if ep == 1 and hasattr(loss_fn, "finalize_epoch1"):
                loss_fn.finalize_epoch1()
            val_diag = validate(model, val_loader, loss_fn)

            if diag["diverged"] or val_diag["diverged"]:
                diverged = True
                break

            if curve_callback is not None:
                curve_callback({
                    "epoch": total_epochs,
                    "stage": 1,
                    "train_loss": diag["loss"],
                    "val_loss_own": val_diag["val_loss"],
                    "val_mse": val_diag["val_mse"],
                    "val_crps": val_diag["val_crps"],
                    "val_nll": val_diag["val_nll"],
                    "sigma_mean": diag["sigma_mean"],
                    "sigma_min": diag["sigma_min"],
                    "grad_norm_mu": diag["grad_norm_mu"],
                    "grad_norm_logvar": diag["grad_norm_logvar"],
                    "lr": lr,
                })

            es_val = val_diag["val_crps"] if es_metric == "crps" else val_diag["val_loss"]
            early_stop(es_val, model)
            if early_stop.early_stop:
                break

        best_epoch = early_stop.best_epoch
        early_stop.restore_best(model)
        val_loss_best = early_stop.best_loss
        final_val = validate(model, val_loader, loss_fn)
        val_crps_best = final_val["val_crps"]

        if loss_name == "mse_only":
            model.eval()
            val_preds = []
            val_targets = []
            with torch.no_grad():
                for X_b, y_b in val_loader:
                    m, _ = model(X_b)
                    val_preds.append(m)
                    val_targets.append(y_b)
            if val_preds and val_targets:
                res = torch.cat(val_targets) - torch.cat(val_preds)
                sigma_val = float(torch.sqrt(torch.mean(res**2)).item())
                sigma_val = max(sigma_val, 1e-4)
                with torch.no_grad():
                    model.logvar_head.weight.zero_()
                    model.logvar_head.bias.fill_(2.0 * math.log(sigma_val))

                val_crps_best = validate(model, val_loader, loss_fn)["val_crps"]

    train_time_sec = time.time() - t_start

    return {
        "best_epoch": best_epoch,
        "total_epochs": total_epochs,
        "switch_epoch": switch_epoch,
        "diverged": diverged,
        "val_loss_best": val_loss_best,
        "val_crps_best": val_crps_best,
        "train_time_sec": train_time_sec,
    }

class MCDropoutPredictor:

    def __init__(self, model, mc_samples=config.CONFIG.get("mc_samples", 100), chunk_size=100,
                 max_rows_per_pass=20_000, device=None):
        self.model = model
        self.mc_samples = mc_samples
        self.chunk_size = chunk_size

        self.max_rows_per_pass = max_rows_per_pass
        self.device = device or (next(model.parameters()).device if list(model.parameters()) else DEVICE)

    def predict_components(self, X):

        if isinstance(X, np.ndarray):
            X_tensor = torch.tensor(X, dtype=torch.float32, device=self.device)
        else:
            X_tensor = X.to(self.device)

        N = X_tensor.shape[0]
        self.model.train()

        means_list = []
        vars_list = []

        with torch.no_grad():
            rows_cap = max(1, self.max_rows_per_pass // max(N, 1))
            eff_chunk = max(1, min(self.chunk_size, rows_cap))
            for i in range(0, self.mc_samples, eff_chunk):
                cur_chunk = min(eff_chunk, self.mc_samples - i)
                X_chunk = X_tensor.repeat(cur_chunk, 1)
                mean_chunk, log_var_chunk = self.model(X_chunk)
                std_chunk = torch.exp(0.5 * torch.clamp(log_var_chunk, min=-15.0, max=15.0))
                var_chunk = std_chunk ** 2

                m_np = mean_chunk.view(cur_chunk, N, -1).cpu().numpy()
                v_np = var_chunk.view(cur_chunk, N, -1).cpu().numpy()

                means_list.append(m_np)
                vars_list.append(v_np)
                del X_chunk, mean_chunk, log_var_chunk, std_chunk, var_chunk

        del X_tensor
        if getattr(self.device, "type", None) == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        mu_k = np.concatenate(means_list, axis=0)
        var_k = np.concatenate(vars_list, axis=0)
        return mu_k, var_k

    def predict(self, X):

        mu_k, var_k = self.predict_components(X)
        pred_mean = np.mean(mu_k, axis=0)
        epistemic_var = np.var(mu_k, axis=0, ddof=0)
        aleatoric_var = np.mean(var_k, axis=0)
        return pred_mean, epistemic_var, aleatoric_var
