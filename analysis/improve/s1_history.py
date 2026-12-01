"""Retrain the selected S1 regime-aware RNN (n_h=16, tau=16, eta=1e-3, lambda=0.1, seed 0) and save
per-epoch training/validation losses for both stages. Checks it reproduces the saved model.
Run from the repo root:  PYTHONPATH=src python analysis/improve/s1_history.py
"""
import json
import numpy as np, pandas as pd
from regrnn.joint import DRAFT, train_stage1, train_stage2, validation_losses
from regrnn.study import prepare_paper_set

prep = prepare_paper_set("S1")
tr, va = prep.seq("train"), prep.seq("val")
m1, r1 = train_stage1(tr, va, prep.K, 16, 16, 1e-3, 0, DRAFT["max_epochs"])
m2, r2 = train_stage2(m1, tr, va, 16, 1e-3, 0.1, DRAFT["max_epochs"], "joint")
l1, l2 = validation_losses(m2, tr, va)
saved = json.load(open("results/paper/S1/metrics.json"))["selected"]["Regime-aware RNN (joint stage 2)"]
print(f"reproduced val L1 {l1:.6f} L2 {l2:.6f} | saved {saved['val_L1']:.6f} {saved['val_L2']:.6f} | epochs {r1.epochs_run}+{r2.epochs_run}")
rows = [{"stage": 1, "epoch": i + 1, "train": a, "val": b} for i, (a, b) in enumerate(zip(r1.history_train, r1.history_val))] + \
       [{"stage": 2, "epoch": i + 1, "train": a, "val": b} for i, (a, b) in enumerate(zip(r2.history_train, r2.history_val))]
pd.DataFrame(rows).to_csv("results/paper/S1/training_history.csv", index=False)
print(pd.DataFrame(rows).groupby("stage").agg(first_train=("train", "first"), last_train=("train", "last"), min_val=("val", "min")))
