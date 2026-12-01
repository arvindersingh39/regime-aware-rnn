# ARCH(11), GARCH(2,1) and ARMA(1,1)-GARCH(2,1) with t errors on the paper's synthetic sets S1-S3.
# Same specifications as the S&P 500 study; fitted on each set's training split (first 60%), then
# run one step ahead through validation and test with parameters held fixed.
suppressPackageStartupMessages(library(fGarch))
filter_garch <- function(par, y, h0) {
  g <- function(nm) { v <- par[grepl(paste0("^", nm, "[0-9]+$"), names(par))]; if (length(v)) v else numeric(0) }
  ar <- g("ar"); ma <- g("ma"); al <- g("alpha"); be <- g("beta"); mu <- par["mu"]; om <- par["omega"]
  n <- length(y); m <- h <- e <- numeric(n)
  for (t in 1:n) {
    m[t] <- mu
    for (i in seq_along(ar)) if (t > i) m[t] <- m[t] + ar[i] * y[t - i]
    for (j in seq_along(ma)) if (t > j) m[t] <- m[t] + ma[j] * e[t - j]
    h[t] <- om
    for (i in seq_along(al)) h[t] <- h[t] + al[i] * (if (t > i) e[t - i]^2 else h0)
    for (j in seq_along(be)) h[t] <- h[t] + be[j] * (if (t > j) h[t - j] else h0)
    e[t] <- y[t] - m[t]
  }
  data.frame(mean = m, sd = sqrt(h))
}
models <- c("ARCH(11)" = "~garch(11,0)", "GARCH(2,1)" = "~garch(2,1)", "ARMA(1,1)-GARCH(2,1)" = "~arma(1,1)+garch(2,1)")
for (s in c("S1", "S2", "S3")) {
  d <- read.csv(file.path("results/paper", s, "predictions.csv"), check.names = FALSE)
  y <- d$y_next; tr <- d$split == "train"
  res <- data.frame(row = d$row, split = d$split, y = y)
  for (nm in names(models)) {
    fit <- garchFit(as.formula(models[[nm]]), data = y[tr], cond.dist = "std", trace = FALSE)
    f <- filter_garch(fit@fit$par, y, var(y[tr]))
    k <- 201:sum(tr)
    cat(sprintf("%s %-22s check vs fGarch sd: %.1e  nu %.1f\n", s, nm, max(abs(f$sd[k] - sqrt(fit@h.t[k]))), fit@fit$par["shape"]))
    res[[paste("mean |", nm)]] <- f$mean; res[[paste("sd |", nm)]] <- f$sd
  }
  write.csv(res, file.path("results/paper", s, "garch_forecasts.csv"), row.names = FALSE)
}
