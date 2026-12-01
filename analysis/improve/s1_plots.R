# S1, regime-aware RNN: (1) training and validation loss by epoch; (2) actual vs predicted across a regime switch.
h <- read.csv("results/paper/S1/training_history_rmse.csv")
h <- h[h$epoch <= 30, ]
png("docs/images/fig_s1_training_loss.png", width = 2200, height = 1250, res = 200, family = "Helvetica")
par(mar = c(4.2, 4.8, 3, 1), mgp = c(2.7, 0.7, 0), las = 1)
yl <- c(0, max(h$train_loss, h$val_rmse) * 1.05)
plot(h$epoch, h$train_loss, type = "l", lwd = 2, col = "black", ylim = yl, xlab = "Epoch", ylab = "",
     main = "Training loss and validation RMSE", font.main = 2, cex.main = 1.3)
lines(h$epoch, h$val_rmse, lwd = 2, col = "#B2182B")
legend("topright", bty = "n", lwd = 2, col = c("black", "#B2182B"), legend = c("Training loss", "Validation RMSE"), cex = 1.05)
dev.off()

d <- read.csv("results/paper/S1/predictions.csv", check.names = FALSE)
J <- "Regime-aware RNN (joint stage 2)"
w <- d[d$row >= 4440 & d$row < 4560, ]; t <- w$row + 1
png("docs/images/fig_s1_actual_vs_predicted.png", width = 2600, height = 1600, res = 200, family = "Helvetica")
layout(matrix(1:2, 2), heights = c(2.4, 1))
par(mar = c(1, 4.8, 3, 1), mgp = c(2.7, 0.7, 0), las = 1)
yl <- range(c(w$y_next, w[[paste("forecast |", J)]])); yl <- yl + c(-0.08, 0.08) * diff(yl)
plot(t, w$y_next, type = "n", ylim = yl, xaxs = "i", xaxt = "n", yaxt = "n", xlab = "", ylab = expression(x[t]))
yt <- pretty(yl); axis(2, at = yt, labels = gsub("-", "\u2212", yt))
sw <- t[which(diff(w$k_next) != 0) + 1]
rect(sw, yl[1] - 9, max(t) + 1, yl[2] + 9, col = "#D3DDE8", border = NA)
lines(t, w$y_next, lwd = 1.6, col = "black"); lines(t, w[[paste("forecast |", J)]], lwd = 1.6, col = "#B2182B")
box()
title("Actual and predicted values", font.main = 2, cex.main = 1.3, line = 1.6)
mtext(c("Regime 1: random walk", "Regime 2: AR(1), φ = −0.9"), side = 3, line = 0.2,
      at = c(mean(range(t[t < sw])), mean(range(t[t >= sw]))), cex = 0.95)
legend("topleft", bty = "n", lwd = 2, col = c("black", "#B2182B"), legend = c("Actual", "Predicted"), cex = 1.0)
par(mar = c(4.2, 4.8, 0.8, 1))
p2 <- w[[paste0("P(k=+1) | ", J)]]
plot(t, p2, type = "n", ylim = c(0, 1), xaxs = "i", xlab = "Time step", ylab = "P(regime 2)")
rect(sw, -1, max(t) + 1, 2, col = "#D3DDE8", border = NA)
lines(t, p2, type = "s", lwd = 2, col = "#2166AC"); box()
dev.off()
