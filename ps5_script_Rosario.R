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

elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,          # peak half-hourly demand (GW)
            Temp = max(Temperature),           # daily max temperature (C)
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),       # day of the week
         Lag1 = lag(Peak, 1),                  # yesterday's peak
         Lag7 = lag(Peak, 7),                  # peak one week ago
         TempLag1 = lag(Temp, 1)) |>           # yesterday's max temperature
  filter(!is.na(Lag7)) |>
  as_tibble()

# 3.1b 
elec |>
  ggplot(aes(x = Temp, y = Peak)) +
  geom_point() +
  labs(title = "Peak Electricity Demand vs. Temperature",
       x = "Maximum Daily Temperature (°C)",
       y = "Peak Electricity Demand (GW)") +
  theme_minimal()

# 3.1b. Demand for electricity is in a U-shaped curve. People tend to use least electricity when the temperature is around 20-25 degrees. Electricity usage is increased by heating in colder weather and also significantly so by air-con in hotter weather. People use less electricity for heating and air-con in more temperate conditions.

features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]

# 3.2. Of the 12 combinations, depth = 2, eta = 0.3, and 100 trees performed best with an RMSE of 0.315. Deeper trees generally performed worse, suggesting overfitting.

# 3.3
test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
elec_accuracy(elec_fc)

# 3.3a. Boosting performs best, followed by quadratic regression, random forest, linear regression, and SRW. Models that capture nonlinear relationships forecast peak electricity demand more accurately. Did not complete this in class activity

# 3.3b 
max(elec$Peak[year(elec$Date) <= 2013])

# Days in 2014 exceeding the training data peak
elec_fc |>
  filter(Actual > max(elec$Peak[year(elec$Date) <= 2013]))

# 3.3b. In January 2014 there were 5 days where the demand was above that seen in the training data. Both random forests and boosting under-predicted demand. Trees do not perform well at out-of-sample prediction. Although quadratic regression can carry out good out-of-sample predictions, it usually predicted too high a level of demand. If the peak demand is under-forecast then the electricity grid may not have enough supply and so blackouts may occur.

# 3.4
features2 <- c(features, "TempLag1")       # add yesterday's temperature

elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2 <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                    max_depth = best$depth, learning_rate = best$eta,
                    nthreads = 1, seed = 422)
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag = predict(m_xgb2, test[features2])))
}
elec_accuracy(elec_fc2)

# 3.4. Adding yesterday's temperature reduces RMSE by 19.3% for quadratic regression and 5.7% for boosting. Quadratic regression is now the best model, with an RMSE of 0.272. This suggests that building better features can be more important than choosing a more complex model.

# 4.1
ids <- c("USREC", "GS10", "TB3MS", "UNRATE")
rec_raw <- map(ids, \(id) fredr(series_id = id) |>
                 select(date, value) |>
                 rename(!!id := value)) |>
  reduce(inner_join, by = "date")
write_csv(rec_raw, "data/recession_data.csv")

rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)

# 4.2
rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term = GS10 - TB3MS,                    # term spread
           dunemp = UNRATE - lag(UNRATE, 3),       # 3-month change in unemployment
           rec_h = lead(USREC, h)) |>              # recession h months later
    filter(date >= as.Date("1954-01-01"),
           date <= as.Date("2024-12-01") - months(h))
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]                        # outcomes known by month o
    m_term <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf <- ranger(factor(rec_h) ~ term + dunemp, data = train,
                   probability = TRUE, num.trees = 500)
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y = d$rec_h[o],
      bench = mean(train$rec_h),
      logit_term = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both = predict(m_both, d[o, ], type = "response"),
      forest = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  out
}

set.seed(422)
rec_fc_3 <- rec_race(3)
set.seed(422)
rec_fc_12 <- rec_race(12)
saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")

# 4.3
score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2),
              AUC = as.numeric(auc(y, p, quiet = TRUE)))
}
score(rec_fc_3)
score(rec_fc_12)

# 4.3a
score(rec_fc_3) |> knitr::kable(digits = 4)
score(rec_fc_12) |> knitr::kable(digits = 4)

# 4.3a. Unemployment performs best at h = 3, while the term spread performs best at h = 12. Neither individually beats the benchmark's Brier score at both horizons, but combining them does. Unemployment reflects current economic weakness, while the term spread reflects expectations about future economic conditions, making it a better long-term predictor.

# 4.3b. Random forest underperforms the best logit model at both horizons. Since recessions are rare, the forest has limited examples to learn from, making it more susceptible to overfitting than simpler logit models.

# 4.4
rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "#D55E00") +
  labs(title = "Probability of Recession in Three Months, Logit with Unemployment Change",
       x = "Month being forecast", y = "Probability") +
  theme_minimal()

# 4.4a # The forecast mostly rises once a recession is already underway rather than providing early warning. This limits its usefulness for policymakers trying to prevent recessions, since intervention may come too late. However, it can still help policymakers respond to and reduce the severity of recessions.

# 4.4b
roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)

rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(),
            avg_forecast = mean(logit_unemp),
            share_recession = mean(y))

# 4.4b The forecasts are not well calibrated overall. They overestimate recession probabilities in the 0–10%, 10–20%, and 40–100% groups and underestimate them in the 20–40% group. The 10–20% group is the best calibrated.

rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25),
            FPR = mean(logit_unemp[y == 0] > 0.25))

# 4.4c The manufacturer correctly anticipates 49.1% of recession months but falsely predicts a recession in 5.82% of non-recession months. It should lower the 25% threshold to catch more recessions, even if this increases false alarms, because missing a recession is more costly.
