# Wide, short versions of the two S1 figures, drawn at the shape they take on the results slide
# (stacked one above the other), so nothing is stretched.
h <- read.csv("results/paper/S1/training_history_rmse.csv"); h <- h[h$epoch <= 30, ]
png("docs/images/fig_s1_training_loss_wide.png", width = 3200, height = 720, res = 200, family = "Helvetica")
par(mar = c(3.4, 4.2, 2.2, 1), mgp = c(2.2, 0.6, 0), las = 1, cex.axis = 1.05)
plot(h$epoch, h$train_loss, type = "l", lwd = 2.2, ylim = c(0, 0.5), xlab = "Epoch", ylab = "", xaxs = "i",
     xlim = c(0.5, 30.5))
lines(h$epoch, h$val_rmse, lwd = 2.2, col = "#B2182B")
title("Training loss and validation RMSE", font.main = 2, cex.main = 1.2, line = 0.6)
legend("topright", bty = "n", lwd = 2.2, col = c("black", "#B2182B"), legend = c("Training loss", "Validation RMSE"),
       cex = 1.0, horiz = TRUE)
dev.off()

d <- read.csv("results/paper/S1/predictions.csv", check.names = FALSE)
J <- "Regime-aware RNN (joint stage 2)"
w <- d[d$row >= 4440 & d$row < 4560, ]; t <- w$row + 1; f <- w[[paste("forecast |", J)]]
sw <- t[which(diff(w$k_next) != 0) + 1]
png("docs/images/fig_s1_actual_vs_predicted_wide.png", width = 3200, height = 1100, res = 200, family = "Helvetica")
layout(matrix(1:2, 2), heights = c(2.6, 1))
par(mar = c(0.6, 4.2, 2.6, 1), mgp = c(2.2, 0.6, 0), las = 1, cex.axis = 1.05)
yl <- range(c(w$y_next, f)); yl <- yl + c(-0.06, 0.06) * diff(yl)
plot(t, w$y_next, type = "n", ylim = yl, xaxs = "i", xaxt = "n", yaxt = "n", xlab = "", ylab = expression(x[t]))
yt <- pretty(yl); axis(2, at = yt, labels = gsub("-", "−", yt))
rect(sw, yl[1] - 9, max(t) + 1, yl[2] + 9, col = "#D3DDE8", border = NA)
lines(t, w$y_next, lwd = 1.8); lines(t, f, lwd = 1.8, col = "#B2182B"); box()
title("Actual and predicted values", font.main = 2, cex.main = 1.2, line = 1.3)
mtext(c("Regime 1: random walk", "Regime 2: AR(1), φ = −0.9"), side = 3, line = 0.15,
      at = c(mean(range(t[t < sw])), mean(range(t[t >= sw]))), cex = 0.95)
legend("bottomleft", bty = "n", lwd = 2, col = c("black", "#B2182B"), legend = c("Actual", "Predicted"), horiz = TRUE, cex = 1.0)
par(mar = c(3.4, 4.2, 0.6, 1))
p2 <- w[[paste0("P(k=+1) | ", J)]]
plot(t, p2, type = "n", ylim = c(0, 1), xaxs = "i", xlab = "Time step", ylab = "P(regime 2)", yaxt = "n")
axis(2, at = c(0, 1))
rect(sw, -1, max(t) + 1, 2, col = "#D3DDE8", border = NA)
lines(t, p2, type = "s", lwd = 2.2, col = "#2166AC"); box()
dev.off()
