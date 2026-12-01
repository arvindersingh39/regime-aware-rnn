"""Retrain the selected S1 regime-aware RNN and record, per stage-2 epoch, the training loss and the
validation RMSE of the return forecast. The validation RMSE is computed by wrapping the per-epoch
validation call (read-only, under no_grad), so training is unchanged; the script checks it still
reproduces the saved model.
Run from the repo root:  PYTHONPATH=src python analysis/improve/s1_history_rmse.py
"""
import json, math
import pandas as pd
import regrnn.train as T
from regrnn.joint import DRAFT, train_stage1, train_stage2, validation_losses
from regrnn.study import prepare_paper_set

prep = prepare_paper_set("S1")
tr, va = prep.seq("train"), prep.seq("val")
m1, r1 = train_stage1(tr, va, prep.K, 16, 16, 1e-3, 0, DRAFT["max_epochs"])

rmse = []
orig = T._evaluate_stage_loss
def wrapped(model, loss, train, val):
    out = orig(model, loss, train, val)
    rmse.append(math.sqrt(validation_losses(model, train, val)[1]))
    return out
T._evaluate_stage_loss = wrapped
m2, r2 = train_stage2(m1, tr, va, 16, 1e-3, 0.1, DRAFT["max_epochs"], "joint")
T._evaluate_stage_loss = orig

l1, l2 = validation_losses(m2, tr, va)
saved = json.load(open("results/paper/S1/metrics.json"))["selected"]["Regime-aware RNN (joint stage 2)"]
print(f"reproduced val L2 {l2:.6f} vs saved {saved['val_L2']:.6f}; epochs {r2.epochs_run}; rmse values {len(rmse)}")
pd.DataFrame({"epoch": range(1, len(rmse) + 1), "train_loss": r2.history_train, "val_rmse": rmse}).to_csv(
    "results/paper/S1/training_history_rmse.csv", index=False)
print(f"val RMSE first {rmse[0]:.4f}, min {min(rmse):.4f}, at best epoch {rmse[r2.best_epoch - 1]:.4f}")
