# How the Hamilton filter detects a regime change: Feb-Mar 2020 (validation period, KNS parameters fixed).
# Top: daily log returns with +/- 2 sigma_k of each regime. Bottom: filtered beliefs xi_{t|t}, stacked.
p <- read.csv("results/sp500/predictions.csv", check.names = FALSE)[, c("index", "xi_filt_0", "xi_filt_1", "xi_filt_2")]
r <- read.csv("results/sp500/improve/regime_labels_daily.csv")
d <- merge(p, r, by.x = "index", by.y = "date"); d$date <- as.Date(d$index); d <- d[order(d$date), ]
w <- d[d$date >= as.Date("2020-01-21") & d$date <= as.Date("2020-03-31"), ]
n <- nrow(w); x <- seq_len(n)
sig <- jsonlite::fromJSON("results/kns_sp500_params.json")$sigma
X <- as.matrix(w[, c("xi_filt_0", "xi_filt_1", "xi_filt_2")])
col <- c("#D6DEE8", "#8EA6C2", "#34527A")                     # calm, turbulent, crisis: one hue, light to dark
mm <- function(v) gsub("-", "−", v)
at <- function(s) which(w$date == as.Date(s))

png("docs/images/fig_regime_belief_update.png", width = 3200, height = 1250, res = 200, family = "Helvetica")
layout(matrix(1:2, 2), heights = c(1.7, 1))
par(mar = c(0.6, 4.6, 3.0, 7.2), mgp = c(2.6, 0.7, 0), las = 1, cex.axis = 1.05)
yl <- c(-14, 11)
plot(x, w$r, type = "n", xlim = c(0.5, n + 0.5), ylim = yl, xaxs = "i", xaxt = "n", yaxt = "n", xlab = "",
     ylab = "Daily log return (%)")
yt <- seq(-10, 10, 5); axis(2, at = yt, labels = mm(yt))
for (k in 1:3) { abline(h = c(-2, 2) * sig[k], lty = 2, lwd = 1.1, col = col[k] |> (\(c) if (k == 1) "#9AAAC0" else c)())
  mtext(c("calm", "turbulent", "crisis")[k], side = 4, at = 2 * sig[k] + c(-0.2, 0.2, 0)[k], line = 0.4, las = 1, cex = 0.85,
        col = "grey25") }
mtext("±2σ", side = 4, at = 9.5, line = 0.4, las = 1, cex = 0.85, col = "grey25")
abline(h = 0, lwd = 0.6, col = "grey40")
rect(x - 0.32, 0, x + 0.32, w$r, col = "black", border = NA)
box()
title("Regime detection: the belief updates after every return", font.main = 2, cex.main = 1.25, line = 1.4)
ann <- list(
  list("2020-02-21", "Feb 21:  84% calm"),
  list("2020-02-24", "Feb 24:  −3.4%  →  82% turbulent"),
  list("2020-02-27", "Feb 27:  −4.5%  →  99.7% crisis"))
ya <- c(4.2, 7.0, 9.8)
for (i in 1:3) { j <- at(ann[[i]][[1]]); y0 <- w$r[j]
  segments(j, max(y0, 0) + 0.3, j, ya[i] - 0.5, lwd = 0.9, col = "grey35")
  text(j - 0.4, ya[i], ann[[i]][[2]], adj = c(1, 0.5), cex = 1.0) }

par(mar = c(3.2, 4.6, 0.6, 7.2))
plot(NA, xlim = c(0.5, n + 0.5), ylim = c(0, 1), xaxs = "i", yaxs = "i", xaxt = "n", yaxt = "n", xlab = "",
     ylab = "Regime belief")
axis(2, at = c(0, 0.5, 1), labels = c("0", "0.5", "1"))
cum <- cbind(0, t(apply(X, 1, cumsum)))
for (k in 1:3) rect(x - 0.5, cum[, k], x + 0.5, cum[, k + 1], col = col[k], border = NA)
box()
mo <- which(!duplicated(format(w$date, "%m")))
wk <- which(!duplicated(format(w$date, "%Y-%W")))
axis(1, at = wk, labels = format(w$date[wk], "%b %d"), cex.axis = 0.95)
par(xpd = NA)
legend(n + 0.9, 1.0, bty = "n", fill = rev(col), border = "grey50", legend = rev(c("Calm", "Turbulent", "Crisis")),
       cex = 0.9, y.intersp = 1.1)
dev.off()
cat("days:", n, "\n")
