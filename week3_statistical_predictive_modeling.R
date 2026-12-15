
# Week 3: Statistical Analysis and Predictive Modeling using R
# Dataset: mtcars (built into R)
data("mtcars")
cars <- mtcars

# 1. Data inspection
print(dim(cars))
str(cars)
summary(cars)
print(colSums(is.na(cars)))

# 2. Descriptive statistics and distributions
print(summary(cars[, c("mpg", "wt", "hp")]))
print(sapply(cars[, c("mpg", "wt", "hp")], sd))

png("week3_distributions.png", width=1200, height=450, res=140)
par(mfrow=c(1,3))
hist(cars$mpg, main="MPG distribution", xlab="Miles per gallon")
hist(cars$wt, main="Weight distribution", xlab="Weight (1000 lbs)")
hist(cars$hp, main="Horsepower distribution", xlab="Gross horsepower")
dev.off()
par(mfrow=c(1,1))

# 3. Correlation and hypothesis tests
print(cor(cars[, c("mpg","wt","hp")]))
print(cor.test(cars$mpg, cars$wt, method="pearson"))
print(cor.test(cars$mpg, cars$hp, method="pearson"))

# 4. Fit full model for coefficient tests and residual normality check
model <- lm(mpg ~ wt + hp, data=cars)
print(summary(model))
print(confint(model))
print(shapiro.test(residuals(model)))

png("week3_model_diagnostics_full.png", width=1000, height=900, res=140)
par(mfrow=c(2,2))
plot(model)
dev.off()
par(mfrow=c(1,1))

# 5. Reproducible 75/25 train-test split
set.seed(123)
train_id <- sample(seq_len(nrow(cars)),
                   size=floor(0.75*nrow(cars)))
train <- cars[train_id, ]
test <- cars[-train_id, ]

fit_train <- lm(mpg ~ wt + hp, data=train)
pred_test <- predict(fit_train, newdata=test)

# 6. Five-fold cross-validation on training data only
# install.packages("boot") # run once if required
library(boot)
set.seed(123)
cv_result <- cv.glm(train, fit_train, K=5)
print(cv_result$delta)

# 7. Test metrics
actual <- test$mpg
rmse <- sqrt(mean((actual-pred_test)^2))
mae <- mean(abs(actual-pred_test))
test_r2 <- 1 - sum((actual-pred_test)^2) /
  sum((actual-mean(actual))^2)
metrics <- data.frame(RMSE=rmse, MAE=mae, Test_R_squared=test_r2)
print(metrics)

# 8. Test prediction diagnostic
png("week3_actual_vs_predicted.png", width=800, height=650, res=140)
plot(actual, pred_test, xlab="Actual MPG",
     ylab="Predicted MPG", main="Actual vs Predicted MPG")
abline(0,1,col="red",lty=2)
dev.off()

png("week3_residuals_vs_fitted.png", width=800, height=650, res=140)
plot(fitted(fit_train), residuals(fit_train),
     xlab="Fitted MPG", ylab="Residuals",
     main="Residuals vs Fitted")
abline(h=0,col="red",lty=2)
dev.off()

# 9. Save key outputs
write.csv(metrics, "week3_model_metrics.csv", row.names=FALSE)
write.csv(data.frame(Actual=actual, Predicted=as.numeric(pred_test)),
          "week3_test_predictions.csv", row.names=FALSE)
save(model, fit_train, cv_result, file="week3_model_objects.RData")
