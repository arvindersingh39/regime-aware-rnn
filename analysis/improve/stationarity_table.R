suppressPackageStartupMessages(library(tseries))
d <- read.csv("data/sp500_daily_returns.csv")
r <- log(1 + na.omit(d$sprtrn))          # daily log returns

# Engle's ARCH-LM test, same computation as FinTS::ArchTest(x, lags = 12, demean = FALSE)
ArchTest <- function(x, lags = 12) {
  mat <- embed(x^2, lags + 1)
  fit <- summary(lm(mat[, 1] ~ mat[, -1]))
  stat <- fit$r.squared * length(fit$residuals)
  list(statistic = stat, p.value = pchisq(stat, df = lags, lower.tail = FALSE))
}

adf  <- suppressWarnings(adf.test(r))
pp   <- suppressWarnings(pp.test(r))
kp   <- suppressWarnings(kpss.test(r))
arch <- ArchTest(r, lags = 12)
print(adf); print(pp); print(kp); cat("ARCH LM:", arch$statistic, arch$p.value, "\n")

fp <- function(p, lo = NA, hi = NA) {
  if (!is.na(lo) && p <= lo) return(sprintf("< %.2f", lo))
  if (!is.na(hi) && p >= hi) return(sprintf("> %.2f", hi))
  if (p < 1e-4) return("< 0.0001")
  sprintf("%.3f", p)
}
tab <- data.frame(
  Test = c("Augmented Dickey–Fuller", "Phillips–Perron  Z(\u03b1)", "KPSS (level)", "ARCH-LM (12 lags)"),
  H0   = c("Unit root (non-stationary)", "Unit root (non-stationary)",
           "Stationary in mean", "Constant conditional variance"),
  Stat = gsub("-", "\u2212", c(sprintf("%.2f", adf$statistic), sprintf("%.1f", pp$statistic),
           sprintf("%.3f", kp$statistic), sprintf("%.1f", arch$statistic))),
  P    = c(fp(adf$p.value, 0.01, 0.99), fp(pp$p.value, 0.01, 0.99),
           fp(kp$p.value, 0.01, 0.10), fp(arch$p.value)),
  Res  = c("Reject H0: stationary in mean", "Reject H0: stationary in mean",
           "Do not reject H0: stationary in mean", "Reject H0: variance changes over time"),
  stringsAsFactors = FALSE)

png("docs/images/fig_stationarity_table.png", width = 2400, height = 860, res = 200,
    family = "Helvetica")
par(mar = c(0.5, 0.5, 2.6, 0.5))
plot.new(); plot.window(xlim = c(0, 1), ylim = c(0, 6))
title("Stationarity tests on S&P 500 daily log returns, 1980–2025 (n = 11,595)",
      font.main = 1, cex.main = 1.25)
x  <- c(0.01, 0.23, 0.50, 0.61, 0.715)
hd <- c("Test", "Null hypothesis", "Statistic", "p-value", "Conclusion (5% level)")
yh <- 5.3
segments(0, 5.85, 1, 5.85, lwd = 1.6); segments(0, 4.85, 1, 4.85, lwd = 1)
text(x, yh - 0.12, hd, adj = c(0, 0), font = 2, cex = 1.05)
ys <- c(4.25, 3.25, 2.25, 1.0)
for (i in 1:4) text(x, ys[i] - 0.12, unlist(tab[i, ]), adj = c(0, 0), cex = 1.0)
segments(0, 1.65, 1, 1.65, lwd = 1, lty = 3)                          # mean tests | variance test
segments(0, 0.35, 1, 0.35, lwd = 1.6)
dev.off()
