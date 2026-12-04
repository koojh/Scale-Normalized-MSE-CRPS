import os
import random
import numpy as np
import torch


if "BNN_PROJECT_ROOT" in os.environ:
    ROOT_DIR = os.environ["BNN_PROJECT_ROOT"]
elif "__file__" in globals():
    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
else:

    ROOT_DIR = os.getcwd()

_RESULTS_ENV = os.environ.get("BNN_RESULTS_DIR", "").strip()
if _RESULTS_ENV:
    RESULTS_DIR = _RESULTS_ENV if os.path.isabs(_RESULTS_ENV) else os.path.join(ROOT_DIR, _RESULTS_ENV)
else:
    RESULTS_DIR = os.path.join(ROOT_DIR, "results")


PATHS = {
    "root": ROOT_DIR,
    "data_cache": os.path.join(ROOT_DIR, "data_cache"),
    "toy": os.path.join(ROOT_DIR, "data_cache", "toy"),
    "uci": os.path.join(ROOT_DIR, "data_cache", "uci"),
    "ett": os.path.join(ROOT_DIR, "data_cache", "ett"),
    "results": RESULTS_DIR,
    "figures": os.path.join(ROOT_DIR, "figures"),
    "logs": os.path.join(ROOT_DIR, "logs"),
}


CONFIG = {

    "lr": 1e-4,
    "batch_size": 256,
    "weight_decay": 7e-6,
    "max_epochs": 3000,
    "early_stop_patience": 30,
    "early_stop_min_delta": 0.001,
    "dropout_rate": 0.1,
    "mc_samples": 100,


    "switch_patience": 15,
    "switch_min_epochs": 20,
    "switch_max_epochs": 100,
    "switch_rel_delta": 0.001,


    "lam_grid": [0.1, 0.25, 0.5, 0.75, 0.9],
    "beta_grid": [0.1, 0.25, 0.5, 0.75, 1.0],


    "seeds": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],


    "ensemble_M": 5,
    "ensemble_dropout": 0.0,


    "tcrps_b_min": -5.0,
    "tcrps_datasets": ["yacht", "Stage1_Sine_Truncated"],


    "samples_per_component": 20,


    "uci_batch_size": 256,


    "deterministic_algorithms": False,
    "es_metric": "own",


    "max_output_file_bytes": 45 * 1024 * 1024,
}


def set_seed(seed: int) -> None:

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

    if CONFIG.get("deterministic_algorithms", False):
        torch.use_deterministic_algorithms(True)
