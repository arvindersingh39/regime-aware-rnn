# R-style table for the benchmark slide: ARCH, GARCH, ARMA-GARCH, vanilla RNN on the test days.
g <- read.csv("results/sp500/garch/comparison.csv")
a <- read.csv("results/sp500/improve/comparison_all.csv")
v <- read.csv("results/sp500/improve/vol_rnn_forecasts.csv")
m <- jsonlite::fromJSON("results/sp500/improve/chosen.json")$m
te <- v$split == "test"
mods <- c("ARCH(11)", "GARCH(2,1)", "ARMA(1,1)-GARCH(2,1)")
rmse <- c(sapply(mods, function(x) g$RMSE[g$split == "test" & g$model == x]), sqrt(mean((v$y[te] - m)^2)), sqrt(mean((v$y[te] - m)^2)))
ql <- c(sapply(mods, function(x) a$QLIKE[a$split == "test" & a$stratum == "all" & a$model == x]),
        a$QLIKE[a$split == "test" & a$stratum == "all" & a$model == "Vanilla RNN + variance head"],
        a$QLIKE[a$split == "test" & a$stratum == "all" & a$model == "Regime RNN + variance head"])
lab <- c("ARCH(11)", "GARCH(2,1)", "ARMA(1,1)–GARCH(2,1)", "Vanilla RNN", "Regime-aware RNN")
spec <- c("Constant mean, ARCH variance, t errors", "Constant mean, GARCH variance, t errors",
          "ARMA mean, GARCH variance, t errors", "Elman RNN, t errors", "Markov-switching regimes + RNN, t errors")
print(data.frame(lab, rmse, ql))

png("docs/images/fig_models_test.png", width = 2400, height = 980, res = 200, family = "Helvetica")
par(mar = c(1.4, 0.5, 2.6, 0.5)); plot.new(); plot.window(xlim = c(0, 1), ylim = c(-0.35, 6.4))
title("S&P 500: test results, 2024–2025", font.main = 1, cex.main = 1.25)
x <- c(0.01, 0.27, 0.68, 0.84)
segments(0, 6.2, 1, 6.2, lwd = 1.6)
text(x, 5.45, c("Model", "Specification", "RMSE (%)  ↓", "QLIKE  ↓"), adj = c(0, 0), font = 2, cex = 1.05)
segments(0, 5.15, 1, 5.15)
for (i in 1:5) {
  yy <- 4.35 - (i - 1) * 0.95
  text(x[1], yy, lab[i], adj = c(0, 0), cex = 1.02)
  text(x[2], yy, spec[i], adj = c(0, 0), cex = 1.0)
  text(x[3], yy, sprintf("%.4f", rmse[i]), adj = c(0, 0), cex = 1.02, font = if (rmse[i] == min(rmse)) 2 else 1)
  text(x[4], yy, sprintf("%.4f", ql[i]), adj = c(0, 0), cex = 1.02, font = if (ql[i] == min(ql)) 2 else 1)
}
segments(0, 0.1, 1, 0.1, lwd = 1.6)
mtext("Bold: best in column. Parameters estimated on 1982–2014; RNN settings chosen on 2015–2023.",
      side = 1, line = 0.1, cex = 0.82, adj = 0, at = 0.01)
dev.off()
