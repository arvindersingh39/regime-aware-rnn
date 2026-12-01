# Volatility inside each regime: all days of a KNS regime joined in time order, 63-day rolling
# volatility (black), regime sigma (red), and the 95% range a rolling estimate would show if the
# variance were constant (grey).
d <- read.csv("results/sp500/improve/regime_labels_daily.csv"); d$date <- as.Date(d$date)
names_k <- c("Calm", "Turbulent", "Crisis"); W <- 63
png("docs/images/fig_regime_concat_variance.png", width = 2600, height = 2200, res = 200, family = "Helvetica")
par(mfrow = c(3, 1), mar = c(2.6, 4.8, 3, 1), oma = c(0, 0, 2.4, 0), mgp = c(2.6, 0.7, 0), las = 1)
for (k in 0:2) {
  s <- d[d$k == k, ]; x <- s$r - s$m; n <- nrow(s)
  v <- sqrt(stats::filter(x^2, rep(1 / W, W), sides = 1)) * sqrt(252)
  sig <- s$sigma_k[1] * sqrt(252)
  lo <- sig * sqrt(qchisq(0.025, W) / W); hi <- sig * sqrt(qchisq(0.975, W) / W)
  yl <- range(c(v, lo, hi), na.rm = TRUE); yl <- yl + c(-0.08, 0.08) * diff(yl)
  plot(seq_len(n), v, type = "n", ylim = yl, xaxt = "n", xlab = "", ylab = "Annualised volatility (%)", xaxs = "i")
  title(sprintf("%s regime   (σ = %.1f%% a year)", names_k[k + 1], sig), font.main = 2, cex.main = 1.45, line = 0.9)
  rect(1, lo, n, hi, col = "grey88", border = NA)
  yrs <- as.integer(format(s$date, "%Y")); first <- which(!duplicated(yrs))
  if (k == 2) { keep <- rev(first); pick <- rev(keep[c(TRUE, -diff(keep) > 25)]) } else pick <- first[yrs[first] %% 5 == 0]
  axis(1, at = pick, labels = yrs[pick])
  lines(seq_len(n), v, lwd = 1)
  abline(h = sig, col = "#B2182B", lwd = 2)
  box()
}
mtext("Volatility inside each regime", outer = TRUE, cex = 1.35, font = 2, line = 0.5)
dev.off()
