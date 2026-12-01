"""Regime-aware RNN with a continuous variance head (and a vanilla RNN with the same head).

Why: the original regime-aware RNN forecasts the variance as sum_j pi_j sigma_j^2 with three fixed
KNS levels, so its variance can never exceed the crisis level and cannot drift inside a regime.
Here the network also outputs a scale factor:

    pi_t      = softmax(log xi_{t+1|t} + W_r h_t + b_r)            (regime forecast, as before)
    sigma2_t  = (sum_j pi_tj sigma_j^2) * exp(a . h_t + c)          (regime baseline x learned scale)
    r_{t+1}   ~ m + sigma_t * standardised Student-t(nu),  nu learned

trained on   Student-t NLL + lambda * cross-entropy(pi_t, k_{t+1}).
The vanilla RNN uses the same head with a constant baseline (training variance) and no regimes.

Protocol: parameters fitted on 1982-2014; n_h, lambda and the epoch are chosen on validation NLL;
test is scored once. Three seeds per configuration.

Run from the repo root:  PYTHONPATH=src python analysis/improve/vol_rnn.py
"""
from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from regrnn.study import prepare_sp500

torch.set_num_threads(4)
OUT = Path("results/sp500/improve")
OUT.mkdir(parents=True, exist_ok=True)
prep = prepare_sp500("data/sp500_daily_returns.csv", kns_json="results/kns_sp500_params.json", log=lambda *_: None)
kns = prep.extra["kns"]
M, SIG = float(kns["m"]), np.array(kns["sigma"])
tr, va, te = prep.rows["train"], prep.rows["val"], prep.rows["test"]
N = len(prep.y_next)
T = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)


class VolRNN(nn.Module):
    def __init__(self, d_in, n_h, K, regime, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        Kc = K if regime else 1
        u = lambda *s, fi, fo: (torch.rand(*s, generator=g) * 2 - 1) * math.sqrt(6 / (fi + fo))
        self.regime, self.K = regime, K
        self.Whh = nn.Parameter(u(Kc, n_h, n_h, fi=n_h, fo=n_h))
        self.Wxh = nn.Parameter(u(Kc, n_h, d_in, fi=d_in, fo=n_h))
        self.b = nn.Parameter(torch.zeros(Kc, n_h))
        self.a = nn.Parameter(torch.zeros(n_h))           # variance scale starts at 1
        self.c = nn.Parameter(torch.zeros(()))
        self.nu_raw = nn.Parameter(torch.tensor(1.9))    # nu = 2 + softplus -> about 4
        if regime:
            self.Wr = nn.Parameter(torch.zeros(K, n_h))
            self.br = nn.Parameter(torch.zeros(K))
        self.register_buffer("logsig2", T(np.log(SIG ** 2)))
        self.register_buffer("logvar0", torch.tensor(float(np.log(np.var(prep.y_next[tr])))))

    def step(self, x, xi_f, h):
        hc = torch.tanh(torch.einsum("knm,bm->bkn", self.Whh, h) + torch.einsum("knd,bd->bkn", self.Wxh, x) + self.b)
        return (xi_f[:, :, None] * hc).sum(1) if self.regime else hc[:, 0]

    def heads(self, h, xi_p):
        if self.regime:
            logits = torch.log(xi_p.clamp_min(1e-8)) + h @ self.Wr.T + self.br
            logp = torch.log_softmax(logits, -1)
            base = torch.logsumexp(logp + self.logsig2, -1)
        else:
            logp, base = None, self.logvar0.expand(h.shape[0])
        return logp, base + h @ self.a + self.c

    def nu(self):
        return 2.0 + nn.functional.softplus(self.nu_raw)


def t_nll(y, logvar, nu):
    s = torch.exp(0.5 * logvar) * torch.sqrt((nu - 2) / nu)
    z = (y - M) / s
    return -(torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - 0.5 * torch.log(nu * math.pi) - torch.log(s)
             - (nu + 1) / 2 * torch.log1p(z * z / nu))


def data(regime):
    x = prep.x if regime else prep.x_plain
    return T(x), T(prep.xi_filt), T(prep.xi_pred), T(prep.y_next), T(prep.k_next, torch.int64)


@torch.no_grad()
def run_all(model, regime):
    """Run the whole sequence (train -> val -> test) with one carried state."""
    x, xf, xp, y, k = data(regime)
    h = torch.zeros(1, model.Whh.shape[1])
    lv, lp = torch.empty(N), torch.empty(N, model.K)
    for t in range(N):
        h = model.step(x[t:t + 1], xf[t:t + 1], h)
        logp, logvar = model.heads(h, xp[t:t + 1])
        lv[t] = logvar[0]
        if logp is not None:
            lp[t] = logp[0]
    nll = t_nll(y, lv, model.nu())
    return lv.numpy(), lp.numpy(), nll.numpy()


def train(regime, n_h, lam, seed, B=16, chunk=32, max_ep=80, patience=10):
    torch.manual_seed(seed)
    model = VolRNN(prep.x.shape[1] if regime else prep.x_plain.shape[1], n_h, prep.K, regime, seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x, xf, xp, y, k = data(regime)
    L = len(tr) // B
    idx = torch.as_tensor(tr[: L * B]).view(B, L)            # B contiguous streams of the training years
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(max_ep):
        h = torch.zeros(B, n_h)
        for s0 in range(0, L, chunk):
            h = h.detach()
            loss = 0.0
            for t in range(s0, min(s0 + chunk, L)):
                i = idx[:, t]
                h = model.step(x[i], xf[i], h)
                logp, logvar = model.heads(h, xp[i])
                l = t_nll(y[i], logvar, model.nu()).mean()
                if regime and lam > 0:
                    l = l + lam * nn.functional.nll_loss(logp, k[i])
                loss = loss + l
            opt.zero_grad()
            (loss / chunk).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        _, _, nll = run_all(model, regime)
        v = float(nll[va].mean())
        hist.append(v)
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {kk: vv.clone() for kk, vv in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best, len(hist)


if __name__ == "__main__":
    configs = [("regime", n_h, lam) for n_h, lam in itertools.product((8, 16), (0.1, 1.0))] + \
              [("vanilla", n_h, 0.0) for n_h in (8, 16)]
    rows, keep = [], {}
    for arch, n_h, lam in configs:
        for seed in range(3):
            t0 = time.perf_counter()
            model, vnll, ep = train(arch == "regime", n_h, lam, seed)
            lv, lp, nll = run_all(model, arch == "regime")
            rows.append({"arch": arch, "n_h": n_h, "lam": lam, "seed": seed, "epochs": ep, "nu": float(model.nu()),
                         "val_logscore": -float(nll[va].mean())})
            keep[(arch, n_h, lam, seed)] = (lv, lp, nll)
            print(f"{arch:7s} n_h={n_h:2d} lam={lam:3.1f} seed={seed} epochs={ep:2d} nu={float(model.nu()):5.2f} "
                  f"val log score {-vnll:.4f}  ({time.perf_counter() - t0:.0f} s)", flush=True)
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / "grid.csv", index=False)
    # choose the configuration per architecture by mean validation log score over seeds; test untouched until here
    summ = grid.groupby(["arch", "n_h", "lam"]).val_logscore.mean().reset_index()
    print(summ.to_string(index=False))
    out = pd.DataFrame({"row": np.arange(N), "split": np.select([np.isin(np.arange(N), prep.rows[s]) for s in
                                                                 ("train", "val", "test")], ["train", "val", "test"], default=""),
                        "y": prep.y_next})
    chosen = {}
    for arch in ("regime", "vanilla"):
        s = summ[summ.arch == arch].sort_values("val_logscore").iloc[-1]
        chosen[arch] = {"n_h": int(s.n_h), "lam": float(s.lam)}
        for seed in range(3):
            lv, lp, nll = keep[(arch, int(s.n_h), float(s.lam), seed)]
            out[f"logvar | {arch} | {seed}"] = lv
            out[f"logdens | {arch} | {seed}"] = -nll
            if arch == "regime":
                for j in range(prep.K):
                    out[f"logp{j} | {arch} | {seed}"] = lp[:, j]
    out.to_csv(OUT / "vol_rnn_forecasts.csv", index=False)
    (OUT / "chosen.json").write_text(json.dumps({"chosen": chosen, "m": M, "sigma": SIG.tolist()}, indent=2))
    print("chosen:", chosen)
