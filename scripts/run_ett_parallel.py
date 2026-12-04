import sys
import os
import time
import argparse
import multiprocessing
import torch


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
import BNN_build
import BNN_results
import BNN_main
import BNN_datasets_ett


METHODS = [
    "nll",
    "beta_nll:0.5",
    "crps",
    "hybrid:0.5",
    "two_stage_nll",
    "two_stage_crps",
    "faithful",
    "mse_nll:0.5",
    "mse_only",
]

SEEDS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

_GLOBAL_DATA = None

def init_worker(shared_data):
    global _GLOBAL_DATA
    _GLOBAL_DATA = shared_data


def run_single_ett_job(task_tuple):

    global _GLOBAL_DATA
    if len(task_tuple) == 8:
        task_idx, total_tasks, method_str, seed, backbone, ensemble_M, threads_per_worker, device_str = task_tuple
        smoke, save_predictions = False, True
    else:
        task_idx, total_tasks, method_str, seed, backbone, ensemble_M, smoke, save_predictions, threads_per_worker, device_str = task_tuple


    if device_str == "cpu":
        torch.set_num_threads(threads_per_worker)

    loss_cfg = BNN_main.parse_loss_string(method_str)
    loss_cfg["two_stage_variant"] = "plateau"
    loss_cfg["two_stage_ratio"] = 0.5

    run_key = BNN_results.build_run_key(
        benchmark="ett",
        dataset="ETTh1",
        scenario="MS",
        backbone=backbone,
        loss_name=loss_cfg["name"],
        loss_param=str(loss_cfg["param"]) if loss_cfg.get("param") is not None else "",
        eval_dist="normal",
        es_metric="own",
        split_idx="0",
        seed=str(seed),
        ablation="none",
    )

    tracker = BNN_results.ResultsTracker("ett", backbone, smoke=smoke, overwrite=False)
    safe_key = run_key.replace("|", "_").replace(":", "-").replace("/", "_")
    pred_dir = os.path.join(tracker.base_dir, "predictions", "ett")
    npz_path = os.path.join(pred_dir, f"{safe_key}.npz")


    has_csv = tracker.has_run(run_key)
    has_npz = (not save_predictions) or BNN_results.sharded_npz_exists(npz_path)
    if has_csv and has_npz:
        suffix = " (already logged with .npz)" if save_predictions else " (already logged)"
        return f"[SKIP] [{task_idx}/{total_tasks}] ETTh1 | {backbone} | {method_str} | seed={seed}{suffix}"

    start_t = time.time()
    try:
        data_dict = _GLOBAL_DATA if _GLOBAL_DATA is not None else BNN_datasets_ett.load_ett("ETTh1")

        arch_cfg = {
            "hidden_units": [256, 256],
            "n_hidden_layers": 2,
            "batch_size": 256,
            "is_bounded": False,
        }

        args = argparse.Namespace(
            benchmark="ett",
            backbone=backbone,
            ensemble_M=ensemble_M,
            es_metric="own",
            smoke=smoke,
            overwrite=bool(save_predictions),
            save_predictions=save_predictions,
            ablation="none",
            hidden_units=[256, 256],
            n_hidden_layers=2,
        )

        device = BNN_build.get_device(device_str)

        BNN_main.execute_job(
            benchmark="ett",
            dataset="ETTh1",
            scenario="MS",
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
        return f"[DONE] [{task_idx}/{total_tasks}] ETTh1 | {backbone} | {method_str} | seed={seed} in {elapsed:.1f}s"
    except Exception as e:
        elapsed = time.time() - start_t
        return f"[FAIL] [{task_idx}/{total_tasks}] ETTh1 | {backbone} | {method_str} | seed={seed} after {elapsed:.1f}s: {e}"
    finally:
        if device_str.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Run Full E2-ETTh1 Multi-Horizon Grid (Phase 11)")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel worker processes (default: 4)")
    parser.add_argument("--threads", type=int, default=2, help="Torch threads per worker process (default: 2)")
    parser.add_argument("--device", type=str, default="cpu", help="Device string ('cpu', 'cuda', or 'mps', default: 'cpu')")
    parser.add_argument("--backbone", type=str, default="mcdropout", choices=["mcdropout", "ensemble"], help="UQ backbone (default: mcdropout)")
    parser.add_argument("--ensemble_M", type=int, default=config.CONFIG.get("ensemble_M", 5), help="Number of ensemble members (default: 5)")
    parser.add_argument("--methods", type=str, nargs="+", default=METHODS, help="Methods to run")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="List of seeds to execute")
    parser.add_argument("--smoke", action="store_true", help="Run fast 3-epoch smoke test")
    parser.add_argument("--no_save_predictions", action="store_true", help="Disable saving .npz prediction dumps")
    args = parser.parse_args()

    save_predictions = not args.no_save_predictions


    BNN_results.ResultsTracker("ett", args.backbone, smoke=args.smoke, overwrite=False)

    tasks = []
    task_idx = 0
    total_tasks = len(args.methods) * len(args.seeds)

    for seed in args.seeds:
        for method in args.methods:
            task_idx += 1
            tasks.append((
                task_idx,
                total_tasks,
                method,
                seed,
                args.backbone,
                args.ensemble_M,
                args.smoke,
                save_predictions,
                args.threads,
                args.device,
            ))

    print("==========================================================================")
    print(f"Full E2-ETTh1 Grid Execution (Phase 11)")
    print(f"Backbone: {args.backbone}" + (f" (M={args.ensemble_M})" if args.backbone == "ensemble" else ""))
    print(f"Methods: {len(args.methods)} ({', '.join(args.methods)})")
    print(f"Seeds: {len(args.seeds)} ({args.seeds}) | Smoke: {args.smoke}")
    print(f"Total Runs: {total_tasks}")
    print(f"Workers: {args.workers} processes (threads/worker: {args.threads}, device: {args.device})")
    print(f"Prediction Dumps: {'Enabled (--save_predictions)' if save_predictions else 'Disabled'}")
    print("==========================================================================\n")

    t_start = time.time()
    completed = 0
    skipped = 0
    failed = 0

    print("Pre-loading ETTh1 dataset once into memory...")
    shared_data = BNN_datasets_ett.load_ett("ETTh1")

    mp_ctx = multiprocessing.get_context("spawn") if args.device.startswith("cuda") else multiprocessing
    with mp_ctx.Pool(processes=args.workers, initializer=init_worker, initargs=(shared_data,)) as pool:
        for msg in pool.imap_unordered(run_single_ett_job, tasks):
            if "[SKIP]" in msg:
                skipped += 1
            elif "[DONE]" in msg:
                completed += 1
            elif "[FAIL]" in msg:
                failed += 1
            print(msg, flush=True)

    t_total = time.time() - t_start
    print("\n==========================================================================")
    print(f"Phase 11 E2-ETTh1 Complete!")
    print(f"Total time: {t_total:.1f}s ({t_total/60:.2f} min)")
    print(f"Newly executed: {completed} | Skipped: {skipped} | Failed: {failed}")
    print("==========================================================================")


if __name__ == "__main__":
    main()
