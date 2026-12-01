# One-step-ahead forecasts from the selected ARCH / GARCH / ARMA-GARCH models.
# Parameters are estimated on the training split only, then held fixed and run through
# validation and test (the same protocol as every other model in the study).
# Writes results/sp500/garch/garch_forecasts.csv: mean, sd and log predictive density per row.
suppressPackageStartupMessages(library(fGarch))
d <- read.csv("results/sp500/predictions.csv")
y <- d$y_next; tr <- d$split == "train"
models <- c("ARCH(11)" = "~garch(11,0)", "GARCH(2,1)" = "~garch(2,1)",
            "ARMA(1,1)-GARCH(2,1)" = "~arma(1,1)+garch(2,1)")

filter_garch <- function(par, y, h0) {
  g <- function(nm) { v <- par[grepl(paste0("^", nm, "[0-9]+$"), names(par))]; if (length(v)) v else numeric(0) }
  ar <- g("ar"); ma <- g("ma"); al <- g("alpha"); be <- g("beta")
  mu <- par["mu"]; om <- par["omega"]
  n <- length(y); m <- h <- e <- numeric(n)
  for (t in 1:n) {
    m[t] <- mu
    for (i in seq_along(ar)) if (t > i) m[t] <- m[t] + ar[i] * y[t - i]
    for (j in seq_along(ma)) if (t > j) m[t] <- m[t] + ma[j] * e[t - j]
    h[t] <- om
    for (i in seq_along(al)) h[t] <- h[t] + al[i] * (if (t > i) e[t - i]^2 else h0)
    for (j in seq_along(be)) h[t] <- h[t] + be[j] * (if (t > j) h[t - j] else h0)
    e[t] <- y[t] - m[t]                       # e[t] is only used for forecasts of t+1, t+2, ...
  }
  data.frame(mean = m, sd = sqrt(h))
}

res <- data.frame(row = d$row, split = d$split, y = y)
for (nm in names(models)) {
  fit <- garchFit(as.formula(models[[nm]]), data = y[tr], cond.dist = "std", trace = FALSE)
  p <- fit@fit$par
  f <- filter_garch(p, y, h0 = var(y[tr]))
  # check: our recursion reproduces fGarch's fitted conditional sd on training days (after burn-in)
  k <- 501:sum(tr)
  cat(sprintf("%-22s max |sd - fGarch sd| after day 500: %.2e   persistence %.4f   nu %.2f\n", nm,
              max(abs(f$sd[k] - sqrt(fit@h.t[k]))),
              sum(p[grepl("^(alpha|beta)", names(p))]), p["shape"]))
  res[[paste0("mean | ", nm)]] <- f$mean
  res[[paste0("sd | ", nm)]] <- f$sd
  res[[paste0("logdens | ", nm)]] <- log(dstd(y, mean = f$mean, sd = f$sd, nu = p["shape"]))
  res[[paste0("logdens_norm | ", nm)]] <- dnorm(y, f$mean, f$sd, log = TRUE)
  print(round(fit@fit$matcoef[, 1:2], 4))
}
write.csv(res, "results/sp500/garch/garch_forecasts.csv", row.names = FALSE)
