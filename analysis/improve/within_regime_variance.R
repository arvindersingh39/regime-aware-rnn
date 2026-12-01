# Is the variance constant inside a regime? Returns standardised by their regime's sigma:
# z_t = (r_t - m) / sigma(s_t), with s_t the smoothed KNS regime. If variance is constant within regimes,
# z_t has variance 1 everywhere, no volatility clustering and (near-)normal tails.
d <- read.csv("results/sp500/improve/regime_labels_daily.csv"); d$date <- as.Date(d$date)
z <- (d$r - d$m) / d$sigma_k; rc <- d$r - d$m
roll <- function(x, w = 63) sqrt(stats::filter(x^2, rep(1 / w, w), sides = 1))
vol_r <- roll(rc) * sqrt(252); lvl <- d$sigma_k * sqrt(252); vol_z <- roll(z)
q_r <- Box.test(rc^2, 10, "Ljung-Box")$statistic; q_z <- Box.test(z^2, 10, "Ljung-Box")$statistic
k4 <- function(x) mean((x - mean(x))^4) / var(x)^2 - 3
cat(sprintf("Q(10) squares: raw %.0f, standardised %.0f; excess kurtosis raw %.1f, standardised %.2f\n", q_r, q_z, k4(rc), k4(z)))

png("docs/images/fig_within_regime_variance.png", width = 2600, height = 2300, res = 200, family = "Helvetica")
layout(matrix(c(1, 1, 2, 2, 3, 4), 3, 2, byrow = TRUE), heights = c(1.1, 1, 1.05))
par(mar = c(3.6, 4.6, 2.6, 1), mgp = c(2.5, 0.7, 0), las = 1)
plot(d$date, vol_r, type = "l", lwd = 0.8, ylim = c(0, 75), xlab = "", ylab = "Annualised volatility (%)",
     main = "(a) 63-day rolling volatility of returns and the volatility of the KNS regime", font.main = 1, cex.main = 1.2)
lines(d$date, lvl, type = "s", col = "#B2182B", lwd = 1.3)
legend("topleft", bty = "n", lty = 1, lwd = c(1, 1.5), col = c("black", "#B2182B"),
       legend = c("Rolling volatility of returns", "σ of the KNS regime on that day"))
plot(d$date, vol_z, type = "l", lwd = 0.8, ylim = c(0, 3), xlab = "Year", ylab = "Rolling sd of z",
     main = "(b) After dividing each return by its regime's σ, the rolling sd stays near 1", font.main = 1, cex.main = 1.2)
abline(h = 1, col = "#2166AC", lty = 2, lwd = 1.3)
a_r <- acf(rc^2, 30, plot = FALSE)$acf[-1]; a_z <- acf(z^2, 30, plot = FALSE)$acf[-1]
plot(1:30 - 0.15, a_r, type = "h", lwd = 2, ylim = c(-0.02, 0.3), xlab = "Lag", ylab = "ACF of squares",
     main = "(c) Volatility clustering removed", font.main = 1, cex.main = 1.2)
lines(1:30 + 0.15, a_z, type = "h", lwd = 2, col = "#B2182B"); abline(h = 0)
abline(h = c(-1, 1) * 1.96 / sqrt(nrow(d)), lty = 2, col = "#2166AC")
legend("topright", bty = "n", lwd = 2, col = c("black", "#B2182B"), cex = 0.95,
       legend = c(sprintf("Raw returns²   Q(10) = %s", format(round(q_r), big.mark = ",")), sprintf("z²   Q(10) = %.0f", q_z)))
hist(z, breaks = seq(-12, 12, 0.25), freq = FALSE, xlim = c(-5, 5), col = "grey85", border = "grey35",
     xlab = "z = (r − m) / σ(regime)", ylab = "Density", main = "(d) Within a regime returns are close to normal",
     font.main = 1, cex.main = 1.2)
xs <- seq(-5, 5, 0.01); lines(xs, dnorm(xs), col = "#B2182B", lwd = 2)
legend("topright", bty = "n", cex = 0.95, lty = c(1, NA), lwd = c(2, NA), col = c("#B2182B", NA),
       legend = c("N(0, 1)", sprintf("Excess kurtosis %.2f (raw: %.1f)", k4(z), k4(rc))))
dev.off()
