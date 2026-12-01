# R-style table of the model comparison (validation and test). Run from the repo root.
t <- read.csv("results/sp500/garch/comparison.csv")
var_model <- c("Zero" = "constant", "ARMA(0,1)" = "constant", "Vanilla RNN" = "constant",
               "ARCH(11)" = "ARCH, t errors", "GARCH(2,1)" = "GARCH, t errors",
               "ARMA(1,1)-GARCH(2,1)" = "GARCH, t errors", "KNS (Markov switching)" = "3 regimes",
               "Regime-aware RNN" = "3 regimes")
fmtp <- function(p) ifelse(is.na(p), "", ifelse(p < 0.001, "(p < 0.001)", sprintf("(p = %.3f)", p)))
mn <- function(x) gsub("-", "−", x)

png("results/sp500/garch/fig_model_comparison.png", width = 2600, height = 1640, res = 200, family = "Helvetica")
par(mar = c(1.2, 0.5, 2.6, 0.5))
plot.new(); plot.window(xlim = c(0, 1), ylim = c(2.6, 21))
title("One-step-ahead forecasts of S&P 500 daily log returns", font.main = 1, cex.main = 1.3)
x <- c(0.01, 0.26, 0.43, 0.59, 0.79)
hd <- c("Model", "Variance", "RMSE (%)", "Log score  ↑", "QLIKE  ↓")
yy <- 20.2
segments(0, 20.85, 1, 20.85, lwd = 1.6)
text(x, yy - 0.15, hd, adj = c(0, 0), font = 2, cex = 1.05)
segments(0, 19.6, 1, 19.6, lwd = 1)
y0 <- 18.9
for (s in c("val", "test")) {
  b <- t[t$split == s, ]
  lab <- if (s == "val") "Validation, 2015–2023 (2,264 days)" else "Test, 2024–2025 (501 days)"
  text(0.01, y0 - 0.15, lab, adj = c(0, 0), font = 3, cex = 1.0); y0 <- y0 - 0.95
  best <- c(which.min(b$RMSE), which.max(b$log_score), which.min(b$QLIKE))
  for (i in seq_len(nrow(b))) {
    hl <- b$model[i] == "Regime-aware RNN"
    vals <- c(sprintf("%.4f", b$RMSE[i]), sprintf("%.4f", b$log_score[i]), sprintf("%.4f", b$QLIKE[i]))
    ps <- c(fmtp(b$p_RMSE[i]), fmtp(b$p_log[i]), fmtp(b$p_QLIKE[i]))
    text(x[1] + 0.015, y0 - 0.15, b$model[i], adj = c(0, 0), font = if (hl) 2 else 1, cex = 0.98)
    text(x[2], y0 - 0.15, var_model[b$model[i]], adj = c(0, 0), cex = 0.98)
    for (k in 1:3) {
      text(x[k + 2], y0 - 0.15, mn(vals[k]), adj = c(0, 0), cex = 0.98, font = if (i == best[k]) 2 else 1)
      text(x[k + 2] + 0.072, y0 - 0.15, ps[k], adj = c(0, 0), cex = 0.78, col = "grey30")
    }
    y0 <- y0 - 0.82
  }
  if (s == "val") { segments(0, y0 + 0.25, 1, y0 + 0.25, lwd = 1, lty = 3); y0 <- y0 - 0.35 }
}
segments(0, y0 + 0.25, 1, y0 + 0.25, lwd = 1.6)
mtext(paste("Bold: best in each column within the block.  p: Diebold–Mariano test against the regime-aware RNN.",
            "All parameters estimated on 1982–2014 only."), side = 1, line = 0, cex = 0.85, adj = 0, at = 0.01)
dev.off()
