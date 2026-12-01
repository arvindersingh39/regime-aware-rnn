# Error analysis of the four benchmark models: standardised errors z_t = (r_t - mean_t) / sd_t.
# Ljung-Box on z (left-over correlation in the mean) and on z^2 (left-over volatility clustering);
# ACF plots and the error distribution against the model's own t distribution.
suppressPackageStartupMessages(library(fGarch))
g <- read.csv("results/sp500/garch/garch_forecasts.csv", check.names = FALSE)
v <- read.csv("results/sp500/improve/vol_rnn_forecasts.csv", check.names = FALSE)
m <- jsonlite::fromJSON("results/sp500/improve/chosen.json")$m
y <- g$y; tr <- g$split == "train"
# degrees of freedom: GARCH family refitted on training data (same fits as before); RNN learned nu, 3-seed mean
nu <- c(sapply(c("~garch(11,0)", "~garch(2,1)", "~arma(1,1)+garch(2,1)"), function(f)
  unname(garchFit(as.formula(f), data = y[tr], cond.dist = "std", trace = FALSE)@fit$par["shape"])),
  mean(c(4.461296, 4.580079, 4.590170)))
labs <- c("ARCH(11)", "GARCH(2,1)", "ARMA(1,1)–GARCH(2,1)", "Vanilla RNN")
Z <- list()
for (k in 1:3) { nm <- c("ARCH(11)", "GARCH(2,1)", "ARMA(1,1)-GARCH(2,1)")[k]
  Z[[k]] <- (y - g[[paste("mean |", nm)]]) / g[[paste("sd |", nm)]] }
sd_rnn <- sqrt(rowMeans(sapply(0:2, function(s) exp(v[[paste0("logvar | vanilla | ", s)]]))))
Z[[4]] <- (y - m) / sd_rnn

lb <- function(x, L) { b <- Box.test(x, lag = L, type = "Ljung-Box"); c(b$statistic, b$p.value) }
rows <- list()
for (sp in c("train", "test")) for (k in 1:4) {
  z <- Z[[k]][g$split == sp]
  rows[[length(rows) + 1]] <- data.frame(split = sp, model = labs[k], nu = nu[k],
    Q10_z = lb(z, 10)[1], p10_z = lb(z, 10)[2], Q20_z = lb(z, 20)[1], p20_z = lb(z, 20)[2],
    Q10_z2 = lb(z^2, 10)[1], p10_z2 = lb(z^2, 10)[2], Q20_z2 = lb(z^2, 20)[1], p20_z2 = lb(z^2, 20)[2],
    sd_z = sd(z), skew = mean((z - mean(z))^3) / sd(z)^3, exkurt = mean((z - mean(z))^4) / sd(z)^4 - 3)
}
tab <- do.call(rbind, rows); rownames(tab) <- NULL
write.csv(tab, "results/sp500/improve/error_ljungbox.csv", row.names = FALSE)
print(format(tab, digits = 3))
# raw returns for reference
for (sp in c("train", "test")) { r <- y[g$split == sp] - mean(y[tr])
  cat(sp, "raw returns: Q(10) on r", round(lb(r, 10)[1], 1), " on r^2", round(lb(r^2, 10)[1], 1), "\n") }

# ---- figure: 4 models x (ACF z, ACF z^2, distribution), training period
png("docs/images/fig_error_analysis.png", width = 2600, height = 2900, res = 200, family = "Helvetica")
par(mfrow = c(4, 3), mar = c(4, 4.2, 2.6, 1), oma = c(0, 0, 2.2, 0), mgp = c(2.4, 0.7, 0), las = 1)
band <- 1.96 / sqrt(sum(tr)); L <- 30
for (k in 1:4) {
  z <- Z[[k]][tr]
  for (w in 1:2) {
    x <- if (w == 1) z else z^2
    a <- acf(x, lag.max = L, plot = FALSE)$acf[-1]
    q <- tab[tab$split == "train" & tab$model == labs[k], if (w == 1) c("Q10_z", "p10_z") else c("Q10_z2", "p10_z2")]
    plot(1:L, a, type = "h", lwd = 1.5, ylim = c(-0.08, 0.12), xlab = "Lag", ylab = "ACF",
         main = paste0(labs[k], ": ", if (w == 1) "errors" else "squared errors"), font.main = 1, cex.main = 1.15)
    abline(h = 0); abline(h = c(-band, band), lty = 2, col = "#2166AC", lwd = 1.2)
    legend("topright", bty = "n", cex = 0.95,
           legend = sprintf("Ljung–Box Q(10) = %.1f, p = %s", q[[1]], ifelse(q[[2]] < 0.001, "< 0.001", sprintf("%.3f", q[[2]]))))
  }
  hist(z, breaks = seq(-15, 15, 0.25), freq = FALSE, xlim = c(-5, 5), ylim = c(0, 0.62), col = "grey85", border = "grey35",
       xlab = "Standardised error", ylab = "Density", main = paste0(labs[k], ": error distribution"), font.main = 1, cex.main = 1.15)
  xs <- seq(-5, 5, 0.01)
  lines(xs, dstd(xs, nu = nu[k]), col = "#B2182B", lwd = 2)
  lines(xs, dnorm(xs), col = "#2166AC", lwd = 1.6, lty = 2)
  legend("topright", bty = "n", cex = 0.9, lty = c(1, 2), lwd = c(2, 1.6), col = c("#B2182B", "#2166AC"),
         legend = c(sprintf("Model's t (df = %.1f)", nu[k]), "Normal"))
}
mtext("Standardised one-step errors of the benchmark models, training period 1982–2014 (n = 8,323)", outer = TRUE, cex = 1.15, line = 0.5)
dev.off()

# ---- table figure: Ljung-Box Q(10) on errors and squared errors, training and test
png("docs/images/fig_error_ljungbox.png", width = 2600, height = 900, res = 200, family = "Helvetica")
par(mar = c(1.4, 0.5, 2.6, 0.5)); plot.new(); plot.window(xlim = c(0, 1), ylim = c(0.6, 7.4))
title("Ljung\u2013Box tests on standardised one-step errors, Q(10)", font.main = 1, cex.main = 1.25)
fp <- function(p) ifelse(p < 0.001, "p < 0.001", sprintf("p = %.3f", p))
x <- c(0.01, 0.27, 0.45, 0.63, 0.81)
segments(0, 7.2, 1, 7.2, lwd = 1.6)
text(mean(x[2:3]) + 0.08, 6.55, "Training, 1982\u20132014", font = 2); text(mean(x[4:5]) + 0.08, 6.55, "Test, 2024\u20132025", font = 2)
segments(x[2], 6.2, x[3] + 0.16, 6.2); segments(x[4], 6.2, x[5] + 0.16, 6.2)
text(x, 5.6, c("Model", "Errors", "Squared errors", "Errors", "Squared errors"), adj = c(0, 0), font = 2)
segments(0, 5.3, 1, 5.3)
for (k in 1:4) {
  yy <- 4.5 - (k - 1) * 0.95
  text(x[1], yy, labs[k], adj = c(0, 0))
  j <- 2
  for (sp in c("train", "test")) { r <- tab[tab$split == sp & tab$model == labs[k], ]
    text(x[j], yy, sprintf("%.1f  (%s)", r$Q10_z, fp(r$p10_z)), adj = c(0, 0), cex = 0.95)
    text(x[j + 1], yy, sprintf("%.1f  (%s)", r$Q10_z2, fp(r$p10_z2)), adj = c(0, 0), cex = 0.95); j <- j + 2 }
}
segments(0, 1.15, 1, 1.15, lwd = 1.6)
mtext("For reference, raw returns: Q(10) = 41.3 (errors) and 1,321 (squared) in training; 17.8 and 124.3 in test.",
      side = 1, line = 0.1, cex = 0.82, adj = 0, at = 0.01)
dev.off()
