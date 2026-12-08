install.packages(c("glmnet", "ranger", "xgboost", "pROC", "fredr"))

library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)

fm <- read_csv("data/fredmd_transformed (1).csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>     # next month's change in the unemployment rate
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors: all series this month
y <- fm_u$y_next                                     # target: next month's change

train <- fm_u$date < as.Date("1979-12-01")                                     # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]

# 2.1b - Mean of training and validation samples
mean(y_train)
mean(y_val)

# 2.1b. Both the training mean of 0.00253 and validation mean of -0.005 are near zero. This shows that there was a small rise and then fall in unemployment rates in the training and validation samples respectively. Overall then, there was minimal change in unemployment.

grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)

 # For Lasso, λ was set to 0.01264 and for Ridge, it was 0.28683. If λ is too small then there is insufficient shrinkage and so overfitting occurs. Similarly, if λ is too high, too much shrinkage causes good predictive information to be lost and so underfitting occurs. Therefore, the ideal value of λ is one which is at an optimum point between over and underfitting to minimize prediction error.

first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)

# The Lasso keeps 19 of the 121 series, eliminating the remaining 102 predictors.

# USTPU (5): Employment in trade, transportation and utilities, transformed into monthly growth.

# NDMANEMP (5): Employment in nondurable goods, transformed into monthly growth.

# IPMAT (5): Industrial production of materials, transformed into monthly growth.

# HOUSTW (4): Housing starts in the West, transformed using the natural log.

# CUSR0000SAS (6): CPI for services, transformed into changes in inflation.

# The negative coefficients make sense because stronger employment growth, industrial production growth, and housing activity are generally associated with lower unemployment. The positive coefficient for services inflation acceleration is less intuitive but could reflect inflationary pressures and tighter monetary policy.

# UNRATE itself is not among the 19 predictors selected by the Lasso.

#2.4
origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]           # this month's change in unemployment, for the AR(1)

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results

# 2.4a. There are 360 predictions between 1st January 1990 and 31st December 2019. The Lasso gives the most accurate predictions having the smallest RMSE and MAE; these were 0.136 and 0.107 respectively. The Lasso decreases the accuracy of the AR(1) by roughly 10.53%.

forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)

# 2.4b. The DM value is 3.8003 and has a corresponding p value of 0.0001697. As this is less than 0.05, we are able to reject the null hypothesis and conclude that Lasso produces significantly more accurate forecasts than AR(1).

# 2.4c - Plot the number of predictors selected over time
tibble(date = fm_u$date[origins], n_kept = n_kept) |>
  ggplot(aes(x = date, y = n_kept)) +
  geom_line() +
  labs(title = "Number of Predictors Selected by Lasso Over Time",
       x = "Year",
       y = "Number of Predictors") +
  theme_minimal()

# 2.4c. The Lasso has been shown to pick between 15 and 24 predictors. Overall there is a trend for this number to reduce. Therefore it appears that the Lasso is reasonably responsive to the training data used. However, it always selects a fairly limited number of predictors out of the 121 available.

# 2.5
penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>            # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

penalized_race("UNRATE")    # should match your results in 2.4
penalized_race("HOUST")

# 2.5. Housing starts are most accurately predicted using the Lasso (RMSE = 0.0761). This is almost as good as the AR(1) model (RMSE = 0.0765). The Ridge model is much less accurate (RMSE = 0.102). Housing starts is a less dense data set as the current value is the most informative for the subsequent values. Therefore, Ridge reduces the significance of this key variable but does not effectively remove insignificant variables. The Lasso can successfully remove these, and the AR(1) model only uses last months data for prediction. Compared to housing starts, unemployment is a more dense data set as there are various economic variables which can be used to inform predictions. Consequently, the Ridge model is more suitable for unemployment.


