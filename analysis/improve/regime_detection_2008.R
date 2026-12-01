# Regime detection around the 2008 financial crisis: daily log returns with the smoothed KNS regime shaded.
d <- read.csv("results/sp500/improve/regime_labels_daily.csv"); d$date <- as.Date(d$date)
w <- d[d$date >= as.Date("2006-07-01") & d$date <= as.Date("2010-06-30"), ]
cat("days per regime:", table(w$k), "\n")
fill <- c("#F4F4F4", "#D3DDE8", "#94AAC4")            # calm, turbulent, crisis: one hue, light to dark
labs <- c("Calm (σ = 9.8%)", "Turbulent (σ = 17.9%)", "Crisis (σ = 45.5%)")
png("docs/images/fig_regime_detection_2008.png", width = 2600, height = 1150, res = 200, family = "Helvetica")
par(mar = c(3.2, 4.6, 3.4, 1), mgp = c(2.6, 0.7, 0), las = 1, xpd = FALSE)
yl <- c(-10, 12)
plot(w$date, w$r, type = "n", ylim = yl, xlab = "", ylab = "Daily log return (%)", xaxs = "i", xaxt = "n", yaxt = "n")
yt <- seq(-10, 10, 5); axis(2, at = yt, labels = gsub("-", "\u2212", yt))
run <- rle(w$k); ends <- cumsum(run$lengths); starts <- c(1, head(ends, -1) + 1)
step <- c(diff(as.numeric(w$date)), 1)
for (i in seq_along(run$values))
  rect(w$date[starts[i]], yl[1] - 5, w$date[ends[i]] + step[ends[i]], yl[2] + 5, col = fill[run$values[i] + 1], border = NA)
lines(w$date, w$r, lwd = 0.7)
abline(h = 0, lwd = 0.6, col = "grey30")
ticks <- seq(as.Date("2006-07-01"), as.Date("2010-07-01"), by = "6 months")
axis(1, at = ticks, labels = format(ticks, "%b %Y"))
box()
par(xpd = NA)
legend("top", inset = c(0, -0.13), horiz = TRUE, bty = "n", fill = fill, border = "grey50", legend = labs, cex = 1.0,
       x.intersp = 0.6, text.width = NA)
dev.off()
