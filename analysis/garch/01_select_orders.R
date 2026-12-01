# Order selection for ARCH(q), GARCH(p,q) and ARMA-GARCH on the TRAINING split only.
# Follows TSA10: ARCH-LM and ACF/PACF of squared returns identify ARCH effects; garchFit(cond.dist = "std");
# candidate orders compared by BIC (AIC reported); chosen models checked with Ljung-Box on R and R^2.
# Run from the repo root:  Rscript analysis/garch/01_select_orders.R
suppressPackageStartupMessages({library(fGarch); library(FinTS)})
d <- read.csv("results/sp500/predictions.csv")
y <- d$y_next[d$split == "train"]              # percent log returns, 8,323 training days
out <- "results/sp500/garch"; dir.create(out, showWarnings = FALSE)
cat("training n =", length(y), "\n")

# ---- 1. identification on squared returns
yc <- y - mean(y)
print(ArchTest(y, lags = 12, demean = TRUE))
pa <- pacf(yc^2, lag.max = 30, plot = FALSE)$acf[, 1, 1]
band <- 1.96 / sqrt(length(y))
cat("PACF of centred squared returns, lags 1-30:\n"); print(round(pa, 3))
cat("last PACF lag outside the band within 1-30:", max(which(abs(pa) > band)), "\n")

fit1 <- function(f, dist = "std") {
  m <- garchFit(f, data = y, cond.dist = dist, trace = FALSE)
  ic <- m@fit$ics
  list(model = m, aic = unname(ic["AIC"]), bic = unname(ic["BIC"]), ll = -m@fit$llh)
}
grid <- list()
add <- function(family, label, f) {
  r <- try(fit1(f), silent = TRUE)
  if (inherits(r, "try-error")) { cat("failed:", label, "\n"); return(invisible()) }
  grid[[length(grid) + 1]] <<- data.frame(family = family, model = label, loglik = r$ll,
                                          AIC = r$aic, BIC = r$bic)
  cat(sprintf("%-26s logLik %10.1f  AIC %.4f  BIC %.4f\n", label, r$ll, r$aic, r$bic))
}
# ---- 2. ARCH(q), q = 1..15
for (q in 1:15) add("ARCH", sprintf("ARCH(%d)", q), as.formula(sprintf("~garch(%d,0)", q)))
# ---- 3. GARCH(p,q): p = ARCH lags (alpha), q = GARCH lags (beta)
for (p in 1:3) for (q in 1:3) add("GARCH", sprintf("GARCH(%d,%d)", p, q), as.formula(sprintf("~garch(%d,%d)", p, q)))
g <- do.call(rbind, grid)
best_garch <- g[g$family == "GARCH", ][which.min(g$BIC[g$family == "GARCH"]), "model"]
pq <- as.integer(regmatches(best_garch, gregexpr("[0-9]+", best_garch))[[1]])
# ---- 4. ARMA(a,b) mean with the selected GARCH variance
for (a in 0:2) for (b in 0:2) {
  if (a == 0 && b == 0) next
  add("ARMA-GARCH", sprintf("ARMA(%d,%d)-GARCH(%d,%d)", a, b, pq[1], pq[2]),
      as.formula(sprintf("~arma(%d,%d)+garch(%d,%d)", a, b, pq[1], pq[2])))
}
g <- do.call(rbind, grid)
write.csv(g, file.path(out, "order_selection.csv"), row.names = FALSE)

sel <- sapply(c("ARCH", "GARCH", "ARMA-GARCH"), function(f) { s <- g[g$family == f, ]; s$model[which.min(s$BIC)] })
cat("\nselected by BIC:\n"); print(sel)
cat("selected by AIC:\n"); print(sapply(c("ARCH", "GARCH", "ARMA-GARCH"), function(f) { s <- g[g$family == f, ]; s$model[which.min(s$AIC)] }))
writeLines(sel, file.path(out, "selected.txt"))

# ---- 5. normal vs Student-t errors for the selected GARCH, and diagnostics of the selected models
gf <- as.formula(sprintf("~garch(%d,%d)", pq[1], pq[2]))
cat(sprintf("\n%s  BIC normal %.4f  vs  std %.4f\n", best_garch, fit1(gf, "norm")$bic, fit1(gf, "std")$bic))
spec <- function(lbl) {
  n <- as.integer(regmatches(lbl, gregexpr("[0-9]+", lbl))[[1]])
  if (startsWith(lbl, "ARCH(")) sprintf("~garch(%d,0)", n[1])
  else if (startsWith(lbl, "GARCH(")) sprintf("~garch(%d,%d)", n[1], n[2])
  else sprintf("~arma(%d,%d)+garch(%d,%d)", n[1], n[2], n[3], n[4])
}
for (lbl in sel) {
  m <- fit1(as.formula(spec(lbl)))$model
  z <- residuals(m, standardize = TRUE)
  cat(sprintf("\n== %s ==\n", lbl)); print(round(m@fit$matcoef, 4))
  lb1 <- Box.test(z, lag = 10, type = "Ljung-Box"); lb2 <- Box.test(z^2, lag = 10, type = "Ljung-Box")
  lm <- ArchTest(z, lags = 12)
  cat(sprintf("Ljung-Box Q(10) on z: %.1f (p %.3f) | on z^2: %.1f (p %.3f) | ARCH-LM(12) on z: %.1f (p %.3f)\n",
              lb1$statistic, lb1$p.value, lb2$statistic, lb2$p.value, lm$statistic, lm$p.value))
  saveRDS(m@fit$par, file.path(out, paste0(gsub("[^A-Za-z0-9]", "_", lbl), ".rds")))
}
