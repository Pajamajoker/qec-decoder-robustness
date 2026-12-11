"""Run the full pipeline (or selected stages) for one config.

    python run.py --config configs/mini.json
    python run.py --config configs/mini.json --stages eval,attack,plots
    python run.py --config configs/mini.json --stages train --force   # retrain

Stages are cached: a trained model or generated dataset is reused unless --force is given.
"""
import argparse
import os
import time

import torch

from qecml import experiments, plots, train
from qecml.utils import load_json

STAGES = {
    "data": experiments.stage_data,
    "tune": experiments.stage_tune,
    "train": experiments.stage_train,
    "seeds": experiments.stage_seeds,
    "capacity": experiments.stage_capacity,
    "datasize": experiments.stage_datasize,
    "eval": experiments.stage_eval,
    "attack": experiments.stage_attack,
    "plots": plots.stage_plots,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", default="all", help="comma list of: " + ",".join(STAGES))
    ap.add_argument("--force", action="store_true", help="recompute cached datasets/models")
    a = ap.parse_args()

    cfg = load_json(a.config)
    torch.set_num_threads(cfg.get("threads", 8))
    dev = train.set_device(cfg.get("device", "auto"))
    root = os.path.dirname(os.path.abspath(__file__))
    log_path = os.path.join(root, "results", cfg["name"], "log.txt")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    ctx = experiments.Ctx(cfg, root=root, force=a.force, log=log)
    order = cfg.get("stage_order", list(STAGES))
    stages = order if a.stages == "all" else a.stages.split(",")
    log(f"=== {cfg['name']} :: {', '.join(stages)} :: {time.strftime('%Y-%m-%d %H:%M')} :: device={dev}")
    t_all = time.perf_counter()
    for s in stages:
        t0 = time.perf_counter()
        log(f"[{s}]")
        STAGES[s](ctx)
        log(f"[{s}] done in {time.perf_counter() - t0:.0f}s")
    log(f"=== total {time.perf_counter() - t_all:.0f}s")


if __name__ == "__main__":
    main()
