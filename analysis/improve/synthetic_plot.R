# The paper's three synthetic regime-switching series (Ilhan et al.), true regime 2 shaded.
d <- read.csv("results/sp500/improve/synthetic_sets.csv")
spec <- list(
  list(n = "S1", end = 2000, ttl = "S1: random walk  ↔  AR(1) with φ = −0.9, switching every 500 steps"),
  list(n = "S2", end = 2000, ttl = "S2: two AR(3) processes, Markov switching"),
  list(n = "S3", end = 600,  ttl = "S3: noisy sine wave, period 50  ↔  period 200, Markov switching"))
png("docs/images/fig_synthetic_sets.png", width = 2600, height = 2200, res = 200, family = "Helvetica")
par(mfrow = c(3, 1), mar = c(3.4, 4.6, 2.8, 1), oma = c(0, 0, 2.6, 0), mgp = c(2.4, 0.7, 0), las = 1)
for (p in spec) {
  w <- d[d$t <= p$end, ]; x <- w[[paste0(p$n, "_x")]]; s <- w[[paste0(p$n, "_s")]]
  yl <- range(x) + c(-0.05, 0.05) * diff(range(x))
  plot(w$t, x, type = "n", ylim = yl, xaxs = "i", xlab = "Time step", ylab = expression(x[t]), yaxt = "n")
  yt <- pretty(yl); axis(2, at = yt, labels = gsub("-", "−", yt))
  run <- rle(s); e <- cumsum(run$lengths); b <- c(1, head(e, -1) + 1)
  for (i in seq_along(run$values)) if (run$values[i] == 2) rect(w$t[b[i]], yl[1] - 99, w$t[e[i]] + 1, yl[2] + 99, col = "#D3DDE8", border = NA)
  lines(w$t, x, lwd = 0.8); box()
  title(p$ttl, font.main = 2, cex.main = 1.3, line = 0.8)
}
mtext("Synthetic data", outer = TRUE, cex = 1.35, font = 2, line = 0.6)
dev.off()
