import sys
import os
import time
import argparse
import itertools
import multiprocessing
import torch


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
import BNN_build
import BNN_loader
import BNN_results
import BNN_main


MEAN_COMPLEXITIES = ["Easy", "Hard"]
HETERO_RATIOS = ["Moderate", "Wide"]
OUTLIER_TYPES = ["Clean", "Outliers_1pct", "Outliers_5pct"]

METHODS = [
    "nll",
    "beta_nll:0.5",
    "crps",
    "hybrid:0.5",
    "faithful",
    "mse_nll:0.5",
    "two_stage_crps",
    "mse_only",
]

SEEDS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


def run_single_cell_job(task_tuple):

    if len(task_tuple) == 11:
        (
            task_idx,
            total_tasks,
            mean_comp,
            hetero,
            outlier,
            method_str,
            seed,
            backbone,
            ensemble_M,
            threads_per_worker,
            device_str,
        ) = task_tuple
        smoke = False
    else:
        (
            task_idx,
            total_tasks,
            mean_comp,
            hetero,
            outlier,
            method_str,
            seed,
            backbone,
            ensemble_M,
            smoke,
            threads_per_worker,
            device_str,
        ) = task_tuple


    if device_str == "cpu":
        torch.set_num_threads(threads_per_worker)

    cell_name = f"{mean_comp}_{hetero}_{outlier}"
    loss_cfg = BNN_main.parse_loss_string(method_str)
    loss_cfg["two_stage_variant"] = "plateau"
    loss_cfg["two_stage_ratio"] = 0.5


    run_key = BNN_results.build_run_key(
        benchmark="e1",
        dataset=cell_name,
        scenario="",
        backbone=backbone,
        loss_name=loss_cfg["name"],
        loss_param=str(loss_cfg["param"]) if loss_cfg.get("param") is not None else "",
        eval_dist="normal",
        es_metric="own",
        split_idx="0",
        seed=str(seed),
        ablation="none",
    )

    tracker = BNN_results.ResultsTracker("e1", backbone, smoke=smoke, overwrite=False)
    if tracker.has_run(run_key):
        return f"[SKIP] [{task_idx}/{total_tasks}] {cell_name} | {backbone} | {method_str} | seed={seed} (already logged)"

    start_t = time.time()
    try:
        data_dict = BNN_loader.load_e1_cell_data(
            mean_complexity=mean_comp,
            hetero_ratio=hetero,
            outlier_type=outlier,
            seed=seed,
            n_samples=10000,
        )

        arch_cfg = {
            "hidden_units": [256, 256],
            "n_hidden_layers": 2,
            "batch_size": 256,
            "is_bounded": False,
        }

        args = argparse.Namespace(
            benchmark="e1",
            backbone=backbone,
            ensemble_M=ensemble_M,
            es_metric="own",
            smoke=smoke,
            overwrite=False,
            save_predictions=False,
            ablation="none",
            hidden_units=[256, 256],
            n_hidden_layers=2,
        )

        device = BNN_build.get_device(device_str)

        BNN_main.execute_job(
            benchmark="e1",
            dataset=cell_name,
            scenario="",
            split_idx=0,
            seed=seed,
            data_dict=data_dict,
            arch_cfg=arch_cfg,
            loss_cfg=loss_cfg,
            args=args,
            tracker=tracker,
            device=device,
        )
        elapsed = time.time() - start_t
        return f"[DONE] [{task_idx}/{total_tasks}] {cell_name} | {backbone} | {method_str} | seed={seed} in {elapsed:.1f}s"
    except Exception as e:
        elapsed = time.time() - start_t
        return f"[FAIL] [{task_idx}/{total_tasks}] {cell_name} | {backbone} | {method_str} | seed={seed} after {elapsed:.1f}s: {e}"
    finally:
        if device_str.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Run Full E1 Joint-Difficulty Grid (Phase 10.3)")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel worker processes (default: 4)")
    parser.add_argument("--threads", type=int, default=2, help="Torch threads per worker process (default: 2)")
    parser.add_argument("--device", type=str, default="cpu", help="Device string ('cpu', 'cuda', or 'mps', default: 'cpu')")
    parser.add_argument("--backbone", type=str, default="mcdropout", choices=["mcdropout", "ensemble"], help="UQ backbone (default: mcdropout)")
    parser.add_argument("--ensemble_M", type=int, default=config.CONFIG.get("ensemble_M", 5), help="Number of ensemble members (default: 5)")
    parser.add_argument("--cells", type=str, nargs="+", default=None, help="Optional subset of E1 cell names (e.g. Easy_Moderate_Clean)")
    parser.add_argument("--methods", type=str, nargs="+", default=METHODS, help="Methods to run")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="List of seeds to execute")
    parser.add_argument("--smoke", action="store_true", help="Run fast 3-epoch smoke test")
    args = parser.parse_args()


    BNN_results.ResultsTracker("e1", args.backbone, smoke=args.smoke, overwrite=False)


    cells = list(itertools.product(MEAN_COMPLEXITIES, HETERO_RATIOS, OUTLIER_TYPES))
    if args.cells is not None:
        allowed = set(args.cells)
        cells = [c for c in cells if f"{c[0]}_{c[1]}_{c[2]}" in allowed]
        if not cells:
            raise ValueError(f"No matching E1 cells for --cells {args.cells}")

    tasks = []
    task_idx = 0
    total_tasks = len(cells) * len(args.methods) * len(args.seeds)

    for (mean_comp, hetero, outlier) in cells:
        for seed in args.seeds:
            for method in args.methods:
                task_idx += 1
                tasks.append((
                    task_idx,
                    total_tasks,
                    mean_comp,
                    hetero,
                    outlier,
                    method,
                    seed,
                    args.backbone,
                    args.ensemble_M,
                    args.smoke,
                    args.threads,
                    args.device,
                ))

    print("==========================================================================")
    print(f"Full E1 Joint-Difficulty Grid Execution (Phase 10.3)")
    print(f"Backbone: {args.backbone}" + (f" (M={args.ensemble_M})" if args.backbone == "ensemble" else ""))
    print(f"Cells: {len(cells)} | Smoke: {args.smoke}")
    print(f"Methods: {len(args.methods)} ({', '.join(args.methods)})")
    print(f"Seeds: {len(args.seeds)} ({args.seeds})")
    print(f"Total Runs: {total_tasks}")
    print(f"Workers: {args.workers} processes (threads/worker: {args.threads}, device: {args.device})")
    print("==========================================================================\n")

    t_start = time.time()
    completed = 0
    skipped = 0
    failed = 0

    mp_ctx = multiprocessing.get_context("spawn") if args.device.startswith("cuda") else multiprocessing
    with mp_ctx.Pool(processes=args.workers) as pool:
        for msg in pool.imap_unordered(run_single_cell_job, tasks):
            if "[SKIP]" in msg:
                skipped += 1
            elif "[DONE]" in msg:
                completed += 1
            elif "[FAIL]" in msg:
                failed += 1
            print(msg, flush=True)

    t_total = time.time() - t_start
    print("\n==========================================================================")
    print(f"Phase 10.3 E1 Grid Complete!")
    print(f"Total time: {t_total:.1f}s ({t_total/60:.2f} min)")
    print(f"Newly executed: {completed} | Skipped: {skipped} | Failed: {failed}")
    print("==========================================================================")


if __name__ == "__main__":
    main()
