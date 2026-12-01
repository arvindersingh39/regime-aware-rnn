# R-style table: improved regime RNN vs GARCH family and vanilla RNN, overall (test) and on crisis days.
t <- read.csv("results/sp500/improve/comparison_all.csv")
keep <- c("ARCH(11)", "GARCH(2,1)", "ARMA(1,1)-GARCH(2,1)", "KNS + t", "Regime RNN (original) + t",
          "Vanilla RNN + variance head", "Regime RNN + variance head")
lab <- c("ARCH(11), t errors", "GARCH(2,1), t errors", "ARMA(1,1)-GARCH(2,1), t errors", "KNS Markov switching, t components",
         "Regime RNN, fixed levels, t components", "Vanilla RNN + variance head", "Regime RNN + variance head")
blk <- list(list(s = "test", st = "all"), list(s = "val+test", st = "by k_today=2"))
get <- function(b, m, col) t[t$split == b$s & t$stratum == b$st & t$model == m, col]
fp <- function(p) ifelse(is.na(p), "", ifelse(p < 0.001, "(p < 0.001)", sprintf("(p = %.3f)", p)))
mn <- function(x) gsub("-", "−", x)

png("results/sp500/improve/fig_improved_comparison.png", width = 2700, height = 1250, res = 200, family = "Helvetica")
par(mar = c(1.6, 0.5, 2.6, 0.5)); plot.new(); plot.window(xlim = c(0, 1), ylim = c(0.6, 11.4))
title("Variance forecasts: regime RNN with a variance head vs GARCH", font.main = 1, cex.main = 1.3)
x <- c(0.01, 0.33, 0.495, 0.66, 0.825)
segments(0, 11.2, 1, 11.2, lwd = 1.6)
text(mean(x[2:3]) + 0.07, 10.55, "All test days, 2024–2025 (n = 501)", font = 2, cex = 1.0)
text(mean(x[4:5]) + 0.07, 10.55, "Crisis-regime days, 2015–2025 (n = 167)", font = 2, cex = 1.0)
segments(x[2], 10.15, x[3] + 0.15, 10.15); segments(x[4], 10.15, x[5] + 0.16, 10.15)
text(x, 9.55, c("Model", "Log score ↑", "QLIKE ↓", "Log score ↑", "QLIKE ↓"), adj = c(0, 0), font = 2, cex = 1.0)
segments(0, 9.25, 1, 9.25)
y0 <- 8.35
for (i in seq_along(keep)) {
  hl <- keep[i] == "Regime RNN + variance head"
  text(x[1], y0, lab[i], adj = c(0, 0), font = if (hl) 2 else 1, cex = 0.98)
  for (k in 1:2) for (c in 1:2) {
    col <- c("log_score", "QLIKE")[c]; pc <- c("p_log_vs_ref", "p_QLIKE_vs_ref")[c]
    vals <- sapply(keep, function(m) get(blk[[k]], m, col))
    best <- if (c == 1) which.max(vals) else which.min(vals)
    xx <- x[2 * k + c - 1]
    text(xx, y0, mn(sprintf("%.3f", get(blk[[k]], keep[i], col))), adj = c(0, 0), cex = 0.98, font = if (i == best) 2 else 1)
    text(xx + 0.058, y0, fp(get(blk[[k]], keep[i], pc)), adj = c(0, 0), cex = 0.74, col = "grey30")
  }
  if (i == 5) { segments(0, y0 - 0.35, 1, y0 - 0.35, lty = 3); y0 <- y0 - 0.3 }
  y0 <- y0 - 1.05
}
segments(0, y0 + 0.6, 1, y0 + 0.6, lwd = 1.6)
mtext(paste("Bold: best in column.  p: Diebold–Mariano test against the regime RNN with variance head.",
            "Crisis days: KNS regime of the forecast day is crisis.  RNNs: 3-seed ensemble; settings chosen on 2015–2023."),
      side = 1, line = 0.3, cex = 0.78, adj = 0, at = 0.01)
dev.off()
