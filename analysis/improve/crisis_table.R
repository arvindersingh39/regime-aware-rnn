# R-style table: RMSE and QLIKE on all test days vs crisis-regime days, five models.
t <- read.csv("results/sp500/improve/crisis_table.csv")
mods <- c("ARCH(11)", "GARCH(2,1)", "ARMA(1,1)-GARCH(2,1)", "Vanilla RNN", "Regime-aware RNN")
lab <- c("ARCH(11)", "GARCH(2,1)", "ARMA(1,1)–GARCH(2,1)", "Vanilla RNN", "Regime-aware RNN")
png("docs/images/fig_models_sp500_crisis.png", width = 3000, height = 1000, res = 200, family = "Helvetica")
par(mar = c(1.4, 0.5, 2.6, 0.5)); plot.new(); plot.window(xlim = c(0, 1), ylim = c(-0.4, 7.4))
title("S&P 500: all days vs crisis regime", font.main = 1, cex.main = 1.25)
x <- c(0.01, 0.25, 0.41, 0.60, 0.76)
fp <- function(p) ifelse(is.na(p), "", ifelse(p < 0.001, "(p < 0.001)", sprintf("(p = %.3f)", p)))
segments(0, 7.2, 1, 7.2, lwd = 1.6)
text(x[2] + 0.155, 6.55, "All test days, 2024–2025", font = 2); text(x[4] + 0.155, 6.55, "Crisis-regime days, 2015–2025", font = 2)
segments(x[2], 6.2, x[3] + 0.15, 6.2); segments(x[4], 6.2, x[5] + 0.15, 6.2)
text(x, 5.6, c("Model", "RMSE (%) ↓", "QLIKE ↓", "RMSE (%) ↓", "QLIKE ↓"), adj = c(0, 0), font = 2)
segments(0, 5.3, 1, 5.3)
for (i in 1:5) {
  yy <- 4.5 - (i - 1) * 0.95
  text(x[1], yy, lab[i], adj = c(0, 0), font = if (i == 5) 2 else 1)
  for (b in 1:2) { s <- t[t$block == c("all", "crisis")[b], ]
    for (c in 1:2) { col <- c("RMSE", "QLIKE")[c]; v <- s[[col]][s$model == mods[i]]
      pv <- s[[c("p_RMSE", "p_QLIKE")[c]]][s$model == mods[i]]
      text(x[2 * b + c - 1], yy, sprintf("%.4f", v), adj = c(0, 0), font = if (v == min(s[[col]])) 2 else 1)
      lbl <- if (mods[i] == "Vanilla RNN" && c == 1) "(identical)" else fp(pv)
      text(x[2 * b + c - 1] + 0.058, yy, lbl, adj = c(0, 0), cex = 0.78, col = "grey30") } }
}
segments(0, 0.15, 1, 0.15, lwd = 1.6)
mtext("Bold: lowest value in column. p: Diebold\u2013Mariano test against the regime-aware RNN. Crisis-regime days: KNS regime on the forecast day is crisis (n = 167).",
      side = 1, line = 0.1, cex = 0.82, adj = 0, at = 0.01)
dev.off()
