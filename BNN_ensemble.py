import copy
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import config
import BNN_build


class DeepEnsemble(nn.Module):

    def __init__(self, member_factory=None, M=config.CONFIG.get("ensemble_M", 5), members=None, base_seed=None, device=None):
        super(DeepEnsemble, self).__init__()
        self.M = M
        self.device = device or BNN_build.DEVICE

        if members is not None:
            self.members = nn.ModuleList(members)
            self.M = len(self.members)
        elif member_factory is not None:
            member_list = []
            for m in range(self.M):
                if base_seed is not None:
                    config.set_seed(base_seed * 1000 + m)
                m_model = member_factory()
                member_list.append(m_model)
            self.members = nn.ModuleList(member_list)
        else:
            raise ValueError("Either member_factory or members list must be provided.")

        self.to(self.device)

    def predict_components(self, X):

        if isinstance(X, np.ndarray):
            X_tensor = torch.tensor(X, dtype=torch.float32, device=self.device)
        else:
            X_tensor = X.to(self.device)

        means_list = []
        vars_list = []

        with torch.no_grad():
            for member in self.members:
                member.eval()
                mean, log_var = member(X_tensor)
                std = torch.exp(0.5 * torch.clamp(log_var, min=-15.0, max=15.0))
                var = std ** 2

                means_list.append(mean.cpu().numpy())
                vars_list.append(var.cpu().numpy())

        mu_k = np.stack(means_list, axis=0)
        var_k = np.stack(vars_list, axis=0)
        return mu_k, var_k

    def predict(self, X):

        mu_k, var_k = self.predict_components(X)
        pred_mean = np.mean(mu_k, axis=0)
        epistemic_var = np.var(mu_k, axis=0, ddof=0)
        aleatoric_var = np.mean(var_k, axis=0)
        return pred_mean, epistemic_var, aleatoric_var


def train_deep_ensemble(
    ensemble,
    X_train,
    y_train,
    X_val,
    y_val,
    loss_cfg,
    base_seed,
    batch_size=config.CONFIG.get("batch_size", 256),
    lr=config.CONFIG.get("lr", 1e-4),
    weight_decay=config.CONFIG.get("weight_decay", 7e-6),
    max_epochs=config.CONFIG.get("max_epochs", 3000),
    curve_callback=None,
    es_metric="own",
    device=None,
):

    dev = device or ensemble.device
    t_start = time.time()
    n_members = len(ensemble.members)
    n_members_diverged = 0
    diverged = False

    member_best_epochs = []
    member_total_epochs = []
    member_val_loss_best = []
    member_val_crps_best = []
    switch_epochs = []

    for m, member in enumerate(ensemble.members):
        member_seed = base_seed * 1000 + m
        config.set_seed(member_seed)


        train_loader = BNN_build.create_loader(X_train, y_train, batch_size=batch_size, device=dev, shuffle=True)
        val_loader = BNN_build.create_loader(X_val, y_val, batch_size=batch_size, device=dev, shuffle=False)


        m_curve_cb = curve_callback if m == 0 else None

        res = BNN_build.train_model(
            member,
            train_loader,
            val_loader,
            loss_cfg,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            curve_callback=m_curve_cb,
            es_metric=es_metric,
            device=dev,
        )

        if res["diverged"]:
            n_members_diverged += 1
            diverged = True

        member_best_epochs.append(res["best_epoch"])
        member_total_epochs.append(res["total_epochs"])
        member_val_loss_best.append(res["val_loss_best"])
        member_val_crps_best.append(res["val_crps_best"])
        if res["switch_epoch"] is not None:
            switch_epochs.append(res["switch_epoch"])

        del train_loader, val_loader
        if getattr(dev, "type", None) == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    train_time_sec = time.time() - t_start

    return {
        "best_epoch": int(np.round(np.mean(member_best_epochs))) if member_best_epochs else 0,
        "total_epochs": int(np.sum(member_total_epochs)) if member_total_epochs else 0,
        "switch_epoch": switch_epochs[0] if switch_epochs else None,
        "diverged": diverged,
        "n_members_diverged": n_members_diverged,
        "val_loss_best": float(np.mean(member_val_loss_best)) if member_val_loss_best else float("nan"),
        "val_crps_best": float(np.mean(member_val_crps_best)) if member_val_crps_best else float("nan"),
        "train_time_sec": train_time_sec,
    }
