"""Study figures (proposal §8): one shared style, written to <out>/figures/."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

INK, MUTED, GRID, LINE = "#1f2328", "#59636e", "#d8dee4", "#2f4f6f"
REGIME_FILL = {2: ["#dbe7f3", "#f6dcdf"], 3: ["#cfe3d4", "#f6c977", "#d1495b"]}
REGIME_LINE = {2: ["#2a6fb0", "#b2283b"], 3: ["#4f8f63", "#c98a12", "#b2283b"]}
MODEL_COLOURS = ["#9aa4ae", "#c9cfd5", "#7aa6c2", "#5b8fb0", "#e0a458", "#2f4f6f", "#b2283b", "#6c757d"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "savefig.dpi": 150, "savefig.bbox": "tight"})


def _shade(ax, x, labels, colours, alpha):
    edges = np.flatnonzero(np.diff(labels)) + 1
    for a, b in zip(np.r_[0, edges], np.r_[edges, len(labels)]):
        ax.axvspan(x[a], x[b] if b < len(x) else x[-1], color=colours[labels[a]], alpha=alpha, linewidth=0, zorder=0)


def study_figures(prep, metrics, returns, regimes, nets, out: Path) -> None:
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    K, x = prep.K, prep.index
    cuts = [x[prep.rows["val"][0]], x[prep.rows["test"][0]]]
    fills, lines = REGIME_FILL[K], REGIME_LINE[K]
    net_name = "Regime-aware RNN (joint stage 2)"
    start_name = f"{prep.start_name} (untrained head)"
    focus = K - 1                                         # crisis (S&P) or regime 2 (synthetic)

    # (a) the series and its regimes
    fig, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
    _shade(ax, x, prep.k_today, fills, 0.6)
    ax.plot(x, prep.y_next, color=LINE, linewidth=0.4, zorder=3)
    for c in cuts:
        ax.axvline(c, color=INK, linestyle="--", linewidth=0.9, zorder=4)
    ax.set_ylabel("Target y_{t+1}")
    ax.set_title(f"(a) {prep.name}: the series with its predefined regimes (dashed: validation and test start)")
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(fills, prep.regime_names)], loc="outside upper right",
               ncols=K, frameon=False)
    fig.savefig(fig_dir / "a_series_regimes.png")
    plt.close(fig)

    # (b) test-set regime forecast against the realised regime
    t = prep.rows["test"]
    fig, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
    ax.plot(x[t], regimes[start_name][t, focus], color="#9aa4ae", linewidth=1.1, label=f"{prep.start_name}")
    ax.plot(x[t], regimes[net_name][t, focus], color=lines[focus], linewidth=1.1, label=net_name)
    hit = t[prep.k_next[t] == focus]
    ax.scatter(x[hit], np.full(len(hit), -0.06), s=6, marker="s", color=lines[focus], label="realised")
    ax.set_ylim(-0.1, 1.02)
    ax.set_ylabel(f"P({prep.regime_names[focus]} tomorrow)")
    ax.set_title(f"(b) Test set: forecast probability of {prep.regime_names[focus]} tomorrow, and when it happened")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    fig.savefig(fig_dir / "b_test_regime_forecast.png")
    plt.close(fig)

    # (c) confusion matrices, test
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
    for ax, name in zip(axes, (start_name, net_name)):
        conf = np.array(metrics["regimes"]["test"][name]["confusion"], dtype=float)
        share = conf / np.clip(conf.sum(1, keepdims=True), 1, None)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(K):
            for j in range(K):
                ax.text(j, i, f"{int(conf[i, j])}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.6 else INK)
        ax.set_xticks(range(K), prep.regime_names, fontsize=8)
        ax.set_yticks(range(K), prep.regime_names, fontsize=8)
        ax.set_xlabel("Forecast (most likely)")
        ax.set_ylabel("Realised")
        ax.set_title(name.replace(" (untrained head)", ""), fontsize=9)
    fig.suptitle("(c) Test-set confusion matrices for tomorrow's regime", x=0.01, ha="left", fontweight="bold", fontsize=9.5)
    fig.savefig(fig_dir / "c_confusion.png")
    plt.close(fig)

    # (d) scores on the test split
    score_figure(metrics, fig_dir / "d_scores.png")

    # (e) validation curves of the selected networks
    fig, axes = plt.subplots(1, 3, figsize=(11, 3), layout="constrained")
    joint, head, van = nets[net_name], nets["Regime-aware RNN (head-only stage 2)"], nets["Vanilla RNN"]
    curves = ((axes[0], joint.history["stage1_val"], "(e1) Stage 1, validation L1"),
              (axes[1], joint.history["stage2_val"], f"(e2) Joint stage 2, validation L2 + {joint.lam}·L1"),
              (axes[2], van.history["val"], "(e3) Vanilla RNN, validation L2"))
    for ax, h, title in curves:
        ax.plot(np.arange(1, len(h) + 1), h, color=LINE, marker="o", markersize=2)
        ax.axvline(int(np.argmin(h)) + 1, color=MUTED, linestyle="--", linewidth=0.8)
        ax.set_xlabel("Epoch")
        ax.set_title(title)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    fig.savefig(fig_dir / "e_validation_curves.png")
    plt.close(fig)


def score_figure(metrics: dict, path: Path, split: str = "test") -> None:
    """Goal 1 (regime log loss, all days and switch days) and goal 2 (RMSE vs zero) from metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1.25]})
    reg = metrics["regimes"][split]
    names = list(reg)
    short = [n.replace(" (untrained head)", "\n(untrained head)").replace(" (joint stage 2)", "\n(joint stage 2)")
             .replace(" (head-only stage 2)", "\n(head-only stage 2)") for n in names]
    yy = np.arange(len(names))
    for ax, key, title, colour in ((axes[0], "log_loss", "(d1) Goal 1 · regime log loss, all days", LINE),
                                   (axes[1], "log_loss_switch", f"(d2) Goal 1 · switch days only ({reg[names[0]]['n_switch']})", "#b2283b")):
        vals = [reg[n][key] for n in names]
        best = int(np.nanargmin(vals))
        ax.barh(yy, vals, color=[colour if i == best else "#c9cfd5" for i in range(len(vals))])
        for v, y_ in zip(vals, yy):
            ax.text(v, y_, f" {v:.3f}", va="center", fontsize=7.5)
        ax.set_xlim(0, 1.25 * np.nanmax(vals))
        ax.set_yticks(yy, short if ax is axes[0] else [""] * len(yy), fontsize=7.5)
        ax.set_xlabel("−log P(realised regime), lower is better")
        ax.set_title(title)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax = axes[2]
    ret = metrics["returns"][split]
    names = list(ret)
    zero = ret["Zero"]["rmse"]
    vals = [100 * (ret[n]["rmse"] / zero - 1) for n in names]
    yy = np.arange(len(names))
    best = int(np.argmin(vals))
    ax.barh(yy, vals, color=[LINE if i == best else "#c9cfd5" for i in range(len(vals))])
    lim = max(1.0, max(abs(v) for v in vals))
    for v, y_, n in zip(vals, yy, names):
        pv = metrics["dm_returns_vs_zero"][split].get(n, {}).get("p_value")
        ax.text(max(v, 0) + 0.02 * lim, y_, f"{v:+.2f}%" + (f"  (DM p {pv:.2f})" if pv is not None else ""),
                va="center", fontsize=7.5)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_xlim(min(vals + [0]) * 1.08 - 0.05 * lim, max(vals + [0]) + 0.75 * lim)
    ax.set_yticks(yy, names, fontsize=7.5)
    ax.set_xlabel("Test RMSE change vs. the zero forecast (%), lower is better")
    ax.set_title("(d3) Goal 2 · next-value forecast")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    fig.savefig(path)
    plt.close(fig)
