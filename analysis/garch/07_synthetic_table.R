# R-style table: RMSE and QLIKE on the synthetic test splits (S1-S3) for the five models.
t <- read.csv("results/paper/synthetic_comparison.csv")
mods <- c("ARCH(11)", "GARCH(2,1)", "ARMA(1,1)-GARCH(2,1)", "Vanilla RNN", "Regime-aware RNN")
lab <- c("ARCH(11)", "GARCH(2,1)", "ARMA(1,1)–GARCH(2,1)", "Vanilla RNN", "Regime-aware RNN")
mn <- function(x) gsub("-", "−", x)
png("docs/images/fig_models_synthetic.png", width = 2700, height = 1000, res = 200, family = "Helvetica")
par(mar = c(1.4, 0.5, 2.6, 0.5)); plot.new(); plot.window(xlim = c(0, 1), ylim = c(-0.4, 7.4))
title("Synthetic data: test results", font.main = 1, cex.main = 1.25)
x <- c(0.01, 0.28, 0.40, 0.53, 0.65, 0.78, 0.90)
segments(0, 7.2, 1, 7.2, lwd = 1.6)
for (j in 1:3) { xs <- x[2 * j]; text(xs + 0.105, 6.55, c("S1", "S2", "S3")[j], font = 2, cex = 1.1); segments(xs, 6.2, xs + 0.215, 6.2) }
text(x, 5.6, c("Model", rep(c("RMSE ↓", "QLIKE ↓"), 3)), adj = c(0, 0), font = 2)
segments(0, 5.3, 1, 5.3)
for (i in 1:5) {
  yy <- 4.5 - (i - 1) * 0.95
  text(x[1], yy, lab[i], adj = c(0, 0), font = if (i == 5) 2 else 1)
  for (j in 1:3) { b <- t[t$set == c("S1", "S2", "S3")[j], ]
    for (c in 1:2) { col <- c("RMSE", "QLIKE")[c]; v <- b[[col]][b$model == mods[i]]
      text(x[2 * j + c - 1], yy, mn(sprintf("%.4f", v)), adj = c(0, 0), font = if (v == min(b[[col]])) 2 else 1) } }
}
segments(0, 0.15, 1, 0.15, lwd = 1.6)
mtext("Bold: best in column. Fitted on the first 60% of each series, settings chosen on the next 20%. QLIKE = mean of e²/h + log h on the forecast errors.",
      side = 1, line = 0.1, cex = 0.8, adj = 0, at = 0.01)
dev.off()
