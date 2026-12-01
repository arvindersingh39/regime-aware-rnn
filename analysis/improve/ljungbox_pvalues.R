# Ljung-Box p-values by lag, drawn like the "p values for Ljung-Box Statistic" panel of astsa::sarima()
# (coursework TSA06). Standardised one-step residuals z_t of the four benchmark models, training period 1982-2014.
g <- read.csv("results/sp500/garch/garch_forecasts.csv", check.names = FALSE)
v <- read.csv("results/sp500/improve/vol_rnn_forecasts.csv", check.names = FALSE)
m <- jsonlite::fromJSON("results/sp500/improve/chosen.json")$m
y <- g$y; tr <- g$split == "train"
labs <- c("ARCH(11)", "GARCH(2,1)", "ARMA(1,1)–GARCH(2,1)", "Vanilla RNN", "Regime-aware RNN")
Z <- lapply(c("ARCH(11)", "GARCH(2,1)", "ARMA(1,1)-GARCH(2,1)"), function(nm) (y - g[[paste("mean |", nm)]]) / g[[paste("sd |", nm)]])
sdv <- function(a) sqrt(rowMeans(sapply(0:2, function(s) exp(v[[paste0("logvar | ", a, " | ", s)]]))))
Z[[4]] <- (y - m) / sdv("vanilla"); Z[[5]] <- (y - m) / sdv("regime")
H <- 1:20
pv <- function(x) sapply(H, function(h) Box.test(x, lag = h, type = "Ljung-Box")$p.value)

png("docs/images/fig_ljungbox_pvalues.png", width = 3200, height = 2100, res = 200, family = "Helvetica")
par(mfrow = c(5, 2), mar = c(2.2, 4.2, 2.0, 1), oma = c(2.2, 0, 2.6, 0), mgp = c(2.4, 0.6, 0), las = 1, cex.axis = 1.0)
for (k in 1:5) {
  z <- Z[[k]][tr]
  for (w in 1:2) {
    p <- pv(if (w == 1) z else z^2)
    plot(H, p, ylim = c(0, 1), xlim = c(0.5, 20.5), xaxs = "i", pch = 1, cex = 1.3, lwd = 1.3, xlab = "", ylab = "p value",
         yaxt = "n", main = paste0(labs[k], ": ", if (w == 1) "residuals" else "squared residuals"), font.main = 1, cex.main = 1.15)
    axis(2, at = c(0, 0.5, 1), labels = c("0.0", "0.5", "1.0"))
    abline(h = 0.05, lty = 2, col = "#2166AC", lwd = 1.3)
    cat(sprintf("%-24s %-8s min p = %.3f, p(10) = %.3f, lags below 0.05: %d\n", labs[k], c("z", "z^2")[w], min(p), p[10], sum(p < 0.05)))
  }
}
mtext("LAG (H)", side = 1, outer = TRUE, line = 0.8, cex = 0.85)
mtext("p values for Ljung–Box statistic: standardised residuals, training period 1982–2014", outer = TRUE,
      cex = 1.15, font = 2, line = 0.8)
dev.off()
for (k in 4:5) { z <- Z[[k]][g$split == "test"]; cat(labs[k], "TEST p(10) z =", round(Box.test(z,10,"Ljung-Box")$p.value,3), " z^2 =", round(Box.test(z^2,10,"Ljung-Box")$p.value,3), "\n") }
for (k in 4:5) { z <- Z[[k]][tr]; cat(labs[k], "TRAIN exkurt", round(mean((z-mean(z))^4)/sd(z)^4-3,2), "skew", round(mean((z-mean(z))^3)/sd(z)^3,2), "\n") }
