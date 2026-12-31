
# Assemble all tables for inactive carrier prediction and apply machine learning algorithms.

library(dplyr)
library(tidyr)
library(haven)
library(glmnet)
library(xgboost)
library(tictoc)
library(tidymodels)
library(kernlab)
library(kknn)
library(ggplot2)
library(probably)
library(purrr)
library(tibble)
library(fastshap)
library(shapviz)
library(patchwork)

num_enq_train_sain <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/num_enq_train_sain.rds")
num_enq_test_sain <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/num_enq_test_sain.rds")
data_statut_hepather <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/data_statut_hepather.rds")
data_statut_porteur_inactif <- data_statut_hepather %>% filter(!is.na(porteur_inactif))
baseline <- read_sas("C:/Users/Paul/Documents/res_26122024/baseline.sas7bdat")

data_statut_porteur_inactif <- data_statut_porteur_inactif %>% 
  left_join(baseline %>% select(id_pat, datedn, sexe_homme), by = c("ID_PAT" = "id_pat"))

data_statut_porteur_inactif <- data_statut_porteur_inactif %>% 
  mutate(age = as.numeric(difftime(date_porteur_inactif, datedn, units = "days")) / 365.25)


# Load selected features for each SNDS data source

vars_er_aro_f <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_er_aro_f.rds") %>% select(-porteur_inactif)
vars_er_bio_f <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_er_bio_f.rds") %>% select(-porteur_inactif)
vars_er_cam_f <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_er_cam_f.rds") %>% select(-porteur_inactif)
vars_er_pha_f <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_er_pha_f.rds") %>% select(-porteur_inactif)
vars_er_prs_f <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_er_prs_f.rds") %>% select(-porteur_inactif)
vars_er_tip_f <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_er_tip_f.rds") %>% select(-porteur_inactif)
vars_er_ucd_f <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_er_ucd_f.rds") %>% select(-porteur_inactif)
vars_t_mco_a <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_t_mco_a.rds") %>% select(-porteur_inactif)
vars_t_mco_b <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_t_mco_b.rds") %>% select(-porteur_inactif)
vars_t_mco_d <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_t_mco_d.rds") %>% select(-porteur_inactif)
vars_t_mco_fl <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_t_mco_fl.rds") %>% select(-porteur_inactif)
vars_t_mco_flstc <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_t_mco_flstc.rds") %>% select(-porteur_inactif)
vars_t_mco_fm <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_t_mco_fm.rds") %>% select(-porteur_inactif)
vars_t_mco_fmstc <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_t_mco_fmstc.rds") %>% select(-porteur_inactif)
vars_t_mco_um <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_t_mco_um.rds") %>% select(-porteur_inactif)


# Merge all selected features into a single dataset

df_final_porteur_inactif <- data_statut_porteur_inactif %>% 
  select(NUM_ENQ, porteur_inactif, age, sexe_homme) %>% 
  left_join(vars_er_aro_f, by = "NUM_ENQ") %>% 
  left_join(vars_er_bio_f, by = "NUM_ENQ") %>% 
  left_join(vars_er_cam_f, by = "NUM_ENQ") %>% 
  left_join(vars_er_pha_f, by = "NUM_ENQ") %>% 
  left_join(vars_er_prs_f, by = "NUM_ENQ") %>% 
  left_join(vars_er_tip_f, by = "NUM_ENQ") %>% 
  left_join(vars_er_ucd_f, by = "NUM_ENQ") %>% 
  left_join(vars_t_mco_a, by = "NUM_ENQ") %>% 
  left_join(vars_t_mco_b, by = "NUM_ENQ") %>% 
  left_join(vars_t_mco_d, by = "NUM_ENQ") %>% 
  left_join(vars_t_mco_fl, by = "NUM_ENQ") %>% 
  left_join(vars_t_mco_flstc, by = "NUM_ENQ") %>% 
  left_join(vars_t_mco_fm, by = "NUM_ENQ") %>% 
  left_join(vars_t_mco_fmstc, by = "NUM_ENQ") %>% 
  left_join(vars_t_mco_um, by = "NUM_ENQ")

df_final_porteur_inactif[is.na(df_final_porteur_inactif)] <- 0

table(df_final_porteur_inactif$porteur_inactif)

# Export the final dataset if needed
# writexl::write_xlsx(df_final_porteur_inactif, "C:/Users/Paul/Documents/Dossier_hepaviralgo/df_final_porteur_inactif.xlsx")


# Model development and prediction

# Prepare training and test datasets

train_data <- inner_join(df_final_porteur_inactif, num_enq_train_sain) %>% 
  select(-NUM_ENQ)

train_data$porteur_inactif <- factor(
  train_data$porteur_inactif,
  levels = c(1, 0),
  labels = c("yes", "no")
)

train_data$sexe_homme <- as.factor(train_data$sexe_homme)

names(train_data) <- make.names(names(train_data))


test_data <- inner_join(df_final_porteur_inactif, num_enq_test_sain) %>% 
  select(-NUM_ENQ)

test_data$porteur_inactif <- factor(
  test_data$porteur_inactif,
  levels = c(1, 0),
  labels = c("yes", "no")
)

test_data$sexe_homme <- as.factor(test_data$sexe_homme)

names(test_data) <- make.names(names(test_data))


# Preprocessing: feature filtering and class weighting for inactive carriers

n0 <- sum(train_data$porteur_inactif == "no")
n1 <- sum(train_data$porteur_inactif == "yes")

w0 <- 1
w1 <- n0 / n1

# Optional class weighting (not applied in the current analysis)
# train_data_weighted <- train_data %>% 
#   mutate(weights = importance_weights(ifelse(porteur_inactif == "yes", w1, w0)))

rec <- recipe(porteur_inactif ~ ., data = train_data) %>%
  step_zv(all_predictors()) %>% 
  step_corr(all_numeric_predictors(), threshold = 0.9, method = "spearman") %>% 
  step_dummy(all_nominal_predictors()) %>% 
  # step_log(all_numeric_predictors(), offset = 1) %>% 
  step_center(all_numeric_predictors()) %>% 
  step_scale(all_numeric_predictors())


# Assess the number of predictors remaining after preprocessing

rec_prep <- prep(rec)

data_processed <- juice(rec_prep) # Processed predictor dataset


# 1. Define models and hyperparameters for tuning

# XGBoost
xgb_spec <- boost_tree(
  trees = tune(),
  tree_depth = tune(),
  learn_rate = tune(),
  min_n = tune(),
  sample_size = tune(),
  mtry = tune()
) %>% 
  set_engine("xgboost") %>% 
  set_mode("classification")


# Elastic Net
glmnet_spec <- logistic_reg(
  penalty = tune(),
  mixture = tune() # 0 = ridge, 1 = lasso, 0 < mixture < 1 = elastic net
) %>% 
  set_engine("glmnet") %>% 
  set_mode("classification")


# Radial Support Vector Machine
svm_spec <- svm_rbf(
  cost = tune(),
  rbf_sigma = tune()
) %>% 
  set_engine("kernlab") %>% 
  set_mode("classification")


# K-Nearest Neighbors
knn_spec <- nearest_neighbor(
  neighbors = tune(),
  weight_func = tune(),
  dist_power = tune()
) %>%
  set_engine("kknn") %>% 
  set_mode("classification")


# 2. Create model workflows

wf_xgb <- workflow() %>% add_recipe(rec) %>% add_model(xgb_spec)
wf_glmnet <- workflow() %>% add_recipe(rec) %>% add_model(glmnet_spec)
wf_svm <- workflow() %>% add_recipe(rec) %>% add_model(svm_spec)
wf_knn <- workflow() %>% add_recipe(rec) %>% add_model(knn_spec)


# 3. Define evaluation metrics: PR-AUC for tuning, and Brier score for calibration

metrics <- metric_set(pr_auc, roc_auc, brier_class, f_meas)


# 4. Set up repeated cross-validation (5 folds, 3 repeats)

set.seed(123)
cv_folds <- vfold_cv(train_data, v = 5, repeats = 3, strata = porteur_inactif)


# 5. Define hyperparameter grids using Latin hypercube sampling

# XGBoost
xgb_grid <- grid_latin_hypercube(
  trees(range = c(100, 200)),
  tree_depth(range = c(3, 6)),
  learn_rate(range = c(0.01, 0.1)),
  min_n(range = c(5, 20)),
  sample_prop(range = c(0.6, 0.9)),
  finalize(mtry(), train_data),
  size = 30
)

# Elastic Net
glmnet_grid <- grid_latin_hypercube(
  penalty(range = c(-6, -2)),
  mixture(range = c(0, 1)),
  size = 30
) 

# SVM
svm_grid <- grid_latin_hypercube(
  cost(range = c(-2, 5)),
  rbf_sigma(range = c(-3, 0)),
  size = 30
)

# KNN
knn_grid <- grid_latin_hypercube(
  neighbors(range = c(3, 15)),
  dist_power(range = c(1, 2)),
  weight_func(),
  size = 30
)


# 6. Hyperparameter tuning using cross-validation

tic()
set.seed(123)
res_xgb <- tune_grid(
  wf_xgb,
  resamples = cv_folds,
  grid = xgb_grid,
  metrics = metrics,
  control = control_grid(save_pred = TRUE)
)
toc()

tic()
set.seed(123)
res_glmnet <- tune_grid(
  wf_glmnet,
  resamples = cv_folds,
  grid = glmnet_grid,
  metrics = metrics,
  control = control_grid(save_pred = TRUE)
)
toc()

tic()
set.seed(123)
res_svm <- tune_grid(
  wf_svm,
  resamples = cv_folds,
  grid = svm_grid,
  metrics = metrics,
  control = control_grid(save_pred = TRUE)
)
toc()

tic()
set.seed(123)
res_knn <- tune_grid(
  wf_knn,
  resamples = cv_folds,
  grid = knn_grid,
  metrics = metrics,
  control = control_grid(save_pred = TRUE)
)
toc()


# 7. Select the best hyperparameters based on PR-AUC

best_xgb <- select_best(res_xgb, metric = "pr_auc")
best_glmnet <- select_best(res_glmnet, metric = "pr_auc")
best_svm <- select_best(res_svm, metric = "pr_auc")
best_knn <- select_best(res_knn, metric = "pr_auc")


# 8. Finalize and fit the models on the full training dataset

final_xgb <- finalize_workflow(wf_xgb, best_xgb) %>% fit(train_data)
final_glmnet <- finalize_workflow(wf_glmnet, best_glmnet) %>% fit(train_data)
final_svm <- finalize_workflow(wf_svm, best_svm) %>% fit(train_data)
final_knn <- finalize_workflow(wf_knn, best_knn) %>% fit(train_data)


# 9. Optimize classification thresholds using out-of-fold predictions

xgb_cv_pred <- collect_predictions(res_xgb, parameters = best_xgb)

threshold_perf(
  xgb_cv_pred,
  truth = porteur_inactif,
  estimate = .pred_yes,
  thresholds = seq(0.01, 0.99, 0.01),
  metrics = metric_set(f_meas)
) %>% 
  arrange(desc(.estimate))

seuil_xgb <- 0.07


glmnet_cv_pred <- collect_predictions(res_glmnet, parameters = best_glmnet)

threshold_perf(
  glmnet_cv_pred,
  truth = porteur_inactif,
  estimate = .pred_yes,
  thresholds = seq(0.01, 0.99, 0.01),
  metrics = metric_set(f_meas)
) %>% 
  arrange(desc(.estimate))

seuil_glmnet <- 0.28


svm_cv_pred <- collect_predictions(res_svm, parameters = best_svm)

threshold_perf(
  svm_cv_pred,
  truth = porteur_inactif,
  estimate = .pred_yes,
  thresholds = seq(0.01, 0.99, 0.01),
  metrics = metric_set(f_meas)
) %>% 
  arrange(desc(.estimate))

seuil_svm <- 0.28


knn_cv_pred <- collect_predictions(res_knn, parameters = best_knn)

threshold_perf(
  knn_cv_pred,
  truth = porteur_inactif,
  estimate = .pred_yes,
  thresholds = seq(0.01, 0.99, 0.01),
  metrics = metric_set(f_meas)
) %>% 
  arrange(desc(.estimate)) %>% 
  print(n = 30)

seuil_knn <- 0.335

seuil_tabpfn <- 0.32
seuil_tabicl <- 0.35


# Evaluate predictions from all models and compare performance using bootstrap

N_BOOT <- 2000
set.seed(123)


# Helper function to compute performance metrics from a tibble

compute_metrics <- function(df, seuil, prob_col = ".pred_yes", include_cal = TRUE) {
  eps <- 1e-15
  
  df <- df %>%
    mutate(.pred_class = factor(
      ifelse(.data[[prob_col]] >= seuil, "yes", "no"),
      levels = c("yes", "no")
    ))
  
  f1 <- f_meas(df, truth = porteur_inactif, estimate = .pred_class)$.estimate
  auc <- roc_auc(df, truth = porteur_inactif, .data[[prob_col]])$.estimate
  brier <- brier_class(df, truth = porteur_inactif, .data[[prob_col]])$.estimate
  
  prev <- mean(df$porteur_inactif == "yes")
  brier_naif <- mean((as.numeric(df$porteur_inactif == "yes") - prev)^2)
  bss <- 1 - (brier / brier_naif)
  
  if (include_cal) {
    y <- as.numeric(df$porteur_inactif == "yes")
    p <- pmin(pmax(df[[prob_col]], eps), 1 - eps)
    logit_p <- log(p / (1 - p))
    
    cal_fit <- glm(y ~ logit_p, family = binomial())
    cal_intercept <- coef(cal_fit)[1]
    cal_slope <- coef(cal_fit)[2]
  } else {
    cal_intercept <- NA_real_
    cal_slope <- NA_real_
  }
  
  tibble(
    f1 = f1,
    auc = auc,
    bss = bss,
    cal_slope = cal_slope,
    cal_intercept = cal_intercept
  )
}


# 1. Generate predictions from the R models

pred_xgb <- predict(final_xgb, new_data = test_data, type = "prob")
pred_glmnet <- predict(final_glmnet, new_data = test_data, type = "prob")
pred_svm <- predict(final_svm, new_data = test_data, type = "prob")
pred_knn <- predict(final_knn, new_data = test_data, type = "prob")

# Load predictions from Python-based models

pred_python <- read.csv("C:/Users/Paul/Documents/Dossier_hepaviralgo/pred_test_python_models_porteur_inactif.csv") %>%
  mutate(porteur_inactif = factor(
    ifelse(porteur_inactif == 1, "yes", "no"),
    levels = c("yes", "no")
  ))


# 2. Create a master tibble containing predictions from all models
# All prediction columns must follow the same test-set row order

test_all <- test_data %>%
  select(porteur_inactif) %>%
  bind_cols(
    xgb = pred_xgb$.pred_yes,
    glmnet = pred_glmnet$.pred_yes,
    svm = pred_svm$.pred_yes,
    knn = pred_knn$.pred_yes,
    tabpfn = pred_python$.pred_yes_tabpfn,
    tabicl = pred_python$.pred_yes_tabicl
    # , clinical = as.numeric(pred_cirrh_clinique$cirrh_clinique)
  )

seuils <- list(
  xgb = seuil_xgb,
  glmnet = seuil_glmnet,
  svm = seuil_svm,
  knn = seuil_knn,
  tabpfn = seuil_tabpfn,
  tabicl = seuil_tabicl
  # , clinical = 0.5
)

model_names_cal <- c("xgb", "glmnet", "svm", "knn", "tabpfn", "tabicl") # Models for which calibration is assessed
model_names_all <- names(seuils) # All models (F1-score and BSS)


# 3. Calculate point estimates

point_estimates <- map_dfr(model_names_all, function(m) {
  df_m <- test_all %>% select(porteur_inactif, .pred_yes = all_of(m))
  
  compute_metrics(
    df_m,
    seuils[[m]],
    include_cal = m %in% model_names_cal
  ) %>%
    mutate(model = m)
})


# 4. Paired bootstrap: use the same resampled observations for all models

boots_shared <- bootstraps(test_all, times = N_BOOT, apparent = FALSE)

boot_all <- imap_dfr(boots_shared$splits, function(split, iter) {
  df_boot <- analysis(split)
  
  map_dfr(model_names_all, function(m) {
    df_m <- df_boot %>% select(porteur_inactif, .pred_yes = all_of(m))
    
    tryCatch(
      compute_metrics(
        df_m,
        seuils[[m]],
        include_cal = m %in% model_names_cal
      ) %>%
        mutate(model = m, iter = iter),
      
      error = function(e) tibble(
        f1 = NA,
        auc = NA,
        bss = NA,
        cal_slope = NA,
        cal_intercept = NA,
        model = m,
        iter = iter
      )
    )
  })
})


# 5. Summarize bootstrap results: percentile 95% confidence intervals by model

results_boot <- boot_all %>%
  pivot_longer(
    cols = c(f1, auc, bss, cal_slope, cal_intercept),
    names_to = "metric",
    values_to = "value"
  ) %>%
  group_by(model, metric) %>%
  summarise(
    ci_low = quantile(value, 0.025, na.rm = TRUE),
    ci_high = quantile(value, 0.975, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  left_join(
    point_estimates %>%
      pivot_longer(
        cols = c(f1, auc, bss, cal_slope, cal_intercept),
        names_to = "metric",
        values_to = "estimate"
      ),
    by = c("model", "metric")
  )


# 6. Visualize model performance and bootstrap confidence intervals

metric_labels <- c(
  auc = "AUC",
  bss = "BSS",
  cal_slope = "Calibration Slope",
  cal_intercept = "Calibration Intercept",
  f1 = "F1-Score"
)

ggplot(results_boot, aes(x = model, y = estimate, colour = model)) +
  geom_point(size = 3) +
  geom_errorbar(aes(ymin = ci_low, ymax = ci_high), width = 0.2) +
  geom_hline(
    data = tibble(
      metric = c("cal_slope", "cal_intercept"),
      reference = c(1, 0)
    ),
    aes(yintercept = reference),
    linetype = "dashed",
    colour = "grey40"
  ) +
  facet_wrap(
    ~ metric,
    scales = "free_y",
    labeller = labeller(metric = metric_labels)
  ) +
  labs(
    title = "Model performance metrics for inactive carrier — 95% CI via paired bootstrap (N = 2000)",
    x = NULL,
    y = "Value"
  ) + 
  scale_x_discrete(labels = c(
    xgb = "XGBoost",
    glmnet = "Elastic Net",
    svm = "SVM",
    knn = "KNN",
    tabpfn = "TabPFN",
    tabicl = "TabICL"
  )) +
  theme_bw() +
  theme(
    legend.position = "none",
    plot.title = element_text(size = 16, face = "bold"),
    axis.text.x = element_text(size = 12),
    axis.title.y = element_text(size = 13),
    strip.text = element_text(size = 13)
  )


# 7. Paired pairwise comparisons using the same bootstrap iterations
# Comparisons are based on confidence intervals and bootstrap p-values

compare_metric_paired <- function(boot_all, name1, name2, metric_name) {
  
  wide <- boot_all %>%
    filter(model %in% c(name1, name2)) %>%
    select(iter, model, value = all_of(metric_name)) %>%
    pivot_wider(names_from = model, values_from = value)
  
  delta <- wide[[name1]] - wide[[name2]]
  delta <- delta[is.finite(delta)]
  
  # Mean bootstrap difference
  mean_diff <- mean(delta)
  
  # Percentile 95% confidence interval
  ci_low <- quantile(delta, 0.025)
  ci_high <- quantile(delta, 0.975)
  
  # Two-sided bootstrap p-value
  p_value <- 2 * min(
    mean(delta <= 0),
    mean(delta >= 0)
  )
  
  p_value <- min(p_value, 1)
  
  tibble(
    model1 = name1,
    model2 = name2,
    metric = metric_name,
    mean_diff = mean_diff,
    ci_low = ci_low,
    ci_high = ci_high,
    p_value = p_value
  )
}


run_all_pairs <- function(models, metric_name) {
  combn(models, 2, simplify = FALSE) %>%
    map_dfr(~ compare_metric_paired(boot_all, .x[1], .x[2], metric_name))
}


f1_comparisons <- run_all_pairs(model_names_all, "f1")
auc_comparisons <- run_all_pairs(model_names_all, "auc") # Clinical rule excluded (no continuous prediction score)


# Apply Holm correction within each metric family

f1_comparisons <- f1_comparisons %>%
  mutate(
    p_adjusted = p.adjust(p_value, method = "holm"),
    significant = p_adjusted < 0.05
  )

auc_comparisons <- auc_comparisons %>%
  mutate(
    p_adjusted = p.adjust(p_value, method = "holm"),
    significant = p_adjusted < 0.05
  )

print(f1_comparisons %>% arrange(desc(significant)))
print(auc_comparisons %>% arrange(desc(significant)))


# SHAP analysis to identify the most important predictors for classification
# KNN is handled using a subsample because SHAP computation is computationally intensive

sv_tabpfn <- shapviz(
  as.matrix(read.csv("C:/Users/Paul/Documents/Dossier_hepaviralgo/shap_tabpfn_porteur_inactif.csv")),
  X = as.matrix(read.csv("C:/Users/Paul/Documents/Dossier_hepaviralgo/X_shap_tabpfn_porteur_inactif.csv"))
)

sv_tabicl <- shapviz(
  as.matrix(read.csv("C:/Users/Paul/Documents/Dossier_hepaviralgo/shap_tabicl_porteur_inactif.csv")),
  X = as.matrix(read.csv("C:/Users/Paul/Documents/Dossier_hepaviralgo/X_shap_tabicl_porteur_inactif.csv"))
)


# Function to compute and visualize SHAP values for a fitted workflow

shap_analysis <- function(workflow, rec, test_data, model_name = "Model",
                          n_display = 10, nsim = 50, X_sample = NULL) {
  
  cat("\n=== SHAP Analysis:", model_name, "===\n")
  
  # 1. Extract fitted model and preprocess test data
  model_fit <- extract_fit_parsnip(workflow)
  
  X_test_full <- bake(prep(rec), new_data = test_data) %>%
    dplyr::select(-porteur_inactif)
  
  # Use a subsample when provided (useful for computationally intensive models such as KNN)
  X_input <- if (!is.null(X_sample)) X_sample else X_test_full
  
  # 2. Define prediction wrapper
  pred_fun <- function(object, newdata) {
    predict(object, new_data = newdata, type = "prob")$.pred_yes
  }
  
  # 3. Compute SHAP values
  set.seed(123)
  shap_values <- fastshap::explain(
    object = model_fit,
    X = X_input,
    pred_wrapper = pred_fun,
    nsim = nsim
  )
  
  # 4. Create shapviz object
  sv <- shapviz(as.matrix(shap_values), X = as.matrix(X_input))
  
  # 5. Generate beeswarm plot
  p <- sv_importance(sv, kind = "beeswarm", max_display = n_display) +
    ggtitle(paste("SHAP Importance —", model_name)) +
    theme_minimal()
  
  print(p)
  
  # 6. Calculate and display feature importance
  importance <- colMeans(abs(shap_values))
  importance <- sort(importance, decreasing = TRUE)
  
  importance_df <- data.frame(
    variable = names(importance),
    shap_mean_abs = round(importance, 4)
  ) %>%
    arrange(desc(shap_mean_abs)) %>%
    slice_head(n = n_display) %>%
    mutate(
      rank = row_number(),
      impact_prob = paste0("±", round(shap_mean_abs * 100, 2), " pts"),
      importance_pct = round(shap_mean_abs / sum(shap_mean_abs) * 100, 1)
    ) %>%
    dplyr::select(rank, variable, shap_mean_abs, impact_prob, importance_pct)
  
  print(importance_df)
  
  invisible(list(
    sv = sv,
    shap_values = shap_values,
    importance = importance_df,
    plot = p
  ))
}


# Run SHAP analysis for all R-based models

results_xgb <- shap_analysis(final_xgb, rec, test_data, "XGBoost")
results_glmnet <- shap_analysis(final_glmnet, rec, test_data, "Elastic Net")
results_svm <- shap_analysis(final_svm, rec, test_data, "SVM")


# KNN: use a subsample of the test set and fewer SHAP simulations

X_test_full <- bake(prep(rec), new_data = test_data) %>%
  dplyr::select(-porteur_inactif)

set.seed(123)
idx <- sample(nrow(X_test_full), min(100, nrow(X_test_full)))
X_test_knn <- X_test_full[idx, ]

results_knn <- shap_analysis(
  workflow = final_knn,
  rec = rec,
  test_data = test_data[idx, ],
  model_name = "KNN",
  n_display = 10,
  nsim = 25,
  X_sample = X_test_knn
)


# SHAP visualization

# Normalize feature names across models

normalize_varnames <- function(x) {
  x <- gsub("\\.", "_", x) # Replace dots with underscores
  x <- gsub("^sexe_homme_X1$", "sexe_homme", x) # Harmonize sex variable name
  x
}


# Apply feature-name normalization to a shapviz object

normalize_sv <- function(sv_obj) {
  colnames(sv_obj$S) <- normalize_varnames(colnames(sv_obj$S))
  colnames(sv_obj$X) <- normalize_varnames(colnames(sv_obj$X))
  sv_obj
}


# Normalize all SHAP objects

results_xgb$sv <- normalize_sv(results_xgb$sv)
results_glmnet$sv <- normalize_sv(results_glmnet$sv)
results_svm$sv <- normalize_sv(results_svm$sv)
results_knn$sv <- normalize_sv(results_knn$sv)
sv_tabpfn <- normalize_sv(sv_tabpfn)
sv_tabicl <- normalize_sv(sv_tabicl)


# Define a common theme for SHAP plots

theme_shap <- theme_minimal() +
  theme(
    plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
    axis.text.y = element_text(size = 11), # Feature names
    axis.text.x = element_text(size = 11), # SHAP values
    axis.title.x = element_text(size = 12),
    axis.title.y = element_text(size = 12),
    legend.text = element_text(size = 10),
    legend.title = element_text(size = 11)
  )


# Generate beeswarm plots for each model

p_xgb <- sv_importance(results_xgb$sv, kind = "beeswarm", max_display = 10) +
  ggtitle("XGBoost") + theme_shap

p_glmnet <- sv_importance(results_glmnet$sv, kind = "beeswarm", max_display = 10) +
  ggtitle("Elastic Net") + theme_shap

p_svm <- sv_importance(results_svm$sv, kind = "beeswarm", max_display = 10) +
  ggtitle("SVM") + theme_shap

p_knn <- sv_importance(results_knn$sv, kind = "beeswarm", max_display = 10) +
  ggtitle("KNN") + theme_shap

p_tabpfn <- sv_importance(sv_tabpfn, kind = "beeswarm", max_display = 10) +
  ggtitle("TabPFN") + theme_shap

p_tabicl <- sv_importance(sv_tabicl, kind = "beeswarm", max_display = 10) +
  ggtitle("TabICL") + theme_shap


# Combine all six models into a 3 × 2 grid

(p_xgb + p_glmnet) / (p_svm + p_knn) / (p_tabpfn + p_tabicl) +
  plot_annotation(
    title = "SHAP Variable Importance for Inactive Carrier — Top 10 per Model",
    theme = theme(plot.title = element_text(size = 14, hjust = 0.5))
  )


# Extract the ten most important features for each model

get_top10 <- function(sv_obj, model_name) {
  shap_matrix <- sv_obj$S # SHAP matrix: observations × features
  imp <- colMeans(abs(shap_matrix))
  top10 <- names(sort(imp, decreasing = TRUE))[1:10]
  
  data.frame(
    variable = top10,
    model = model_name
  )
}


# Combine the top 10 features from all models

top10_all <- bind_rows(
  get_top10(results_xgb$sv, "XGBoost"),
  get_top10(results_glmnet$sv, "Elastic Net"),
  get_top10(results_svm$sv, "SVM"),
  get_top10(results_knn$sv, "KNN"),
  get_top10(sv_tabpfn, "TabPFN"),
  get_top10(sv_tabicl, "TabICL")
)


# Count the number of models in which each feature appears among the top 10

var_counts <- top10_all %>%
  count(variable, name = "n_models") %>%
  arrange(desc(n_models))

print(var_counts)


# Load or save the analysis workspace if needed
# load("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/metrics_results/metrics_porteur_inactif.RData")
# save.image("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/metrics_results/metrics_porteur_inactif.RData")
