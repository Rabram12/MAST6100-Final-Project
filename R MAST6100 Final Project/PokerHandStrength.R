# Poker Hand Strength Project
# How accurately cam different classifications algorithms predict poker hand strength ?
# Models Used:
#  Penalised Multinomial Logistic Regression (GLM)
#  Support Vector Machine (SVM)
#  Random Forest
#  Multilayer pereceptron (Deep Learning)
# 
# Using R Version: R.4.4.2 with additional packages which will be installed below. Quick little note: I used 4.4.2 though the packages were built under 4.4.3, haven't had any issues and works fine for me and I didn't want to go through the whole email for the license process and install another version. 
# Source has 10 classes, as explained further in the report I will be combining the original classes into 4 more broader groups
# Note that the position of the cards in a hand is meaningless and has no effect on the strength of the hand so this script will sort the five ranks and calculate the four suit frequencies.
# The million row test file will not be fully used and I will take a random sample of [20,000] {chk later if good} rows to be used for final evalutation so all the models can be comapred on the same observations.
# Five-fold cross validation will be used to estimate training performance.
#
#
#
# SETUP
#
rm(list = ls()) # used to clear any objects in the environment 
set.seed(121205)  # used so R will produce the same sequence of random numbers every time you run the code.

# Installing some packages I want to use
required_packages <- c("glmnet", "e1071", "ranger", "ggplot2", "keras3", "reticulate")
installed_packages <- vapply(
  required_packages,
  requireNamespace,
  logical(1),
  quietly = TRUE
)
missing_packages <- required_packages[!installed_packages]

if (length(missing_packages) > 0) {
  message(
    "The following R packages are missing and will now be installed: ",
    paste(missing_packages, collapse = ", ")
  )
  
  tryCatch(
    utils::install.packages(
      missing_packages,
      repos = "https://cloud.r-project.org"
    ),
    error = function(e) {
      stop(
        "Package installation failed. Check your internet connection and ",
        "try running the script again. Original message: ",
        conditionMessage(e),
        call. = FALSE
      )
    }
  )
}

# Check again so that the script gives a clear message if any installation failed or a package is unavailable
still_missing <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(still_missing) > 0) {
  stop(
    "These packages could not be installed: ",
    paste(still_missing, collapse = ", "),
    ". Check your R version and internet connection.",
    call. = FALSE
  )
}

# Load the packages after installation/checking.
library(glmnet)
library(e1071)
library(ranger)
library(ggplot2)

# Set up Python for the neural network model
Sys.setenv(RETICULATE_PYTHON = "managed")

# Set TensorFlow as the Keras backend before loading Keras
Sys.setenv(KERAS_BACKEND = "tensorflow")

# Specify the exact Python and TensorFlow versions
reticulate::py_require(
  packages = c("tensorflow==2.16.2", "numpy<2"),
  python_version = "3.11"
)

# Load Keras after setting the backend and Python requirements
library(keras3)

# Set seed for reproducibility (Used my birthday as it's fun)
keras3::set_random_seed(121205)

# Check that TensorFlow has loaded correctly
reticulate::py_run_string(
  "import tensorflow as tf; print('TensorFlow version:', tf.__version__)"
)

if (!dir.exists("results")) dir.create("results")

# Importing and checking the data

column_names <- c(
  "S1", "C1", "S2", "C2", "S3", "C3", "S4", "C4", "S5", "C5", "CLASS"
)

training_file <- file.path("data", "poker-hand-training-true.data")
testing_file <- file.path("data", "poker-hand-testing.data")

if (!file.exists(training_file)) training_file <- "poker-hand-training-true.data"
if (!file.exists(testing_file)) testing_file <- "poker-hand-testing.data"

if (!file.exists(training_file) || !file.exists(testing_file)) {
  stop("Put both .data files in a folder called 'data' or beside this script.")
}


# Files have no header row, Column names need to be added during import

train_raw <- read.csv(training_file, header = FALSE, col.names = column_names)
test_raw <- read.csv(testing_file, header = FALSE, col.names = column_names)#

cat("Training Dimensions:", nrow(train_raw), "rows x", ncol(train_raw), "columns\n")
cat("Test Dimensions:", nrow(test_raw), "rows x", ncol(test_raw), "columns\n")
cat("Missing Values in Training:", sum(is.na(train_raw)), "\n")
cat("Missing values in Test:", sum(is.na(test_raw)),"\n")

#Validate the ranges described in the documentation of the dataset

suit_columns <- paste0("S", 1:5)
rank_columns <- paste0("C", 1:5)
stopifnot(all(unlist(train_raw[suit_columns]) %in% 1:4))
stopifnot(all(unlist(test_raw[suit_columns]) %in% 1:4))
stopifnot(all(unlist(train_raw[rank_columns]) %in% 1:13))
stopifnot(all(unlist(test_raw[rank_columns]) %in% 1:13))
stopifnot(all(train_raw$CLASS %in% 0:9))
stopifnot(all(test_raw$CLASS %in% 0:9))

# A physical card is uniquely determined by its suit and rank. This check
# confirms that no hand contains the same physical card more than once.
count_duplicate_cards <- function(dat) {
  suit_mat <- as.matrix(dat[suit_columns])
  rank_mat <- as.matrix(dat[rank_columns])
  flags <- vapply(seq_len(nrow(dat)), function(i) {
    card_codes <- paste(suit_mat[i, ], rank_mat[i, ], sep = "-")
    anyDuplicated(card_codes) > 0
  }, logical(1))
  sum(flags)
}

cat("Training hands with duplicate physical cards:",
    count_duplicate_cards(train_raw), "\n")

# Record basic checks for the report and for reproducibility.
quality_summary <- data.frame(
  Dataset = c("Training", "Test"),
  Observations = c(nrow(train_raw), nrow(test_raw)),
  Columns_including_target = c(ncol(train_raw), ncol(test_raw)),
  Missing_values = c(sum(is.na(train_raw)), sum(is.na(test_raw)))
)
write.csv(quality_summary, "results/data_quality_summary.csv", row.names = FALSE)

# Addressing the change in class number with the top 5 hands

original_class_names <- c(
  "High card", "One pair", "Two pairs", "Three of a kind",
  "Straight", "Flush", "Full house", "Four of a kind",
  "Straight flush", "Royal flush"
)

original_counts <- as.data.frame(table(factor(
  train_raw$CLASS, levels = 0:9, labels = original_class_names
)))
names(original_counts) <- c("Poker_hand", "Count")
original_counts$Percentage <- 100 * original_counts$Count / sum(original_counts$Count)
print(original_counts)
write.csv(original_counts, "results/original_class_distribution.csv", row.names = FALSE)

p_original <- ggplot(original_counts,
                     aes(x = reorder(Poker_hand, -Count), y = Count)) +
  geom_col(fill = "#315A7D") +
  labs(title = "Original ten-class distribution in the training data",
       x = NULL, y = "Number of hands") +
  theme_minimal(base_size = 11) +
  theme(axis.text.x = element_text(angle = 35, hjust = 1))
ggsave("results/original_class_distribution.png", p_original,
       width = 9, height = 5, dpi = 300)

make_grouped_target <- function(class_code) {
  grouped <- ifelse(
    class_code == 0, "High card",
    ifelse(class_code == 1, "One pair",
           ifelse(class_code == 2, "Two pairs", "Three of a kind or better"))
  )
  factor(grouped, levels = c(
    "High card", "One pair", "Two pairs", "Three of a kind or better"
  ))
}

y_train <- make_grouped_target(train_raw$CLASS)

# The million-row official test file is left untouched until the final sample
# is drawn in Section 8.

four_class_counts <- as.data.frame(table(y_train))
names(four_class_counts) <- c("Hand_group", "Count")
four_class_counts$Percentage <- 100 * four_class_counts$Count / sum(four_class_counts$Count)
print(four_class_counts)
write.csv(four_class_counts, "results/four_class_distribution.csv", row.names = FALSE)

p_grouped <- ggplot(four_class_counts,
                    aes(x = Hand_group, y = Count)) +
  geom_col(fill = "#2D806B") +
  labs(title = "Four-class target distribution",
       x = NULL, y = "Number of training hands") +
  theme_minimal(base_size = 11) +
  theme(axis.text.x = element_text(angle = 20, hjust = 1))
ggsave("results/four_class_distribution.png", p_grouped,
       width = 8, height = 4.5, dpi = 300)


# Feature Engineering 


# Card order in a row is arbitrary. Rank order should not change a poker hand, and neither should the names of the suits. The transformation below creates
# an order-invariant representation from the ten predictors:
# Rank_1 ... Rank_5: the five ranks sorted from lowest to highest
# SuitCount_1 ... SuitCount_4: suit frequencies sorted from highest to lowest
# These features are created without using CLASS. They retain the rank
# multiset and suit-count information needed to define the four target groups.

make_features <- function(dat) {
  rank_mat <- as.matrix(dat[rank_columns])
  suit_mat <- as.matrix(dat[suit_columns])
  
  sorted_ranks <- t(apply(rank_mat, 1, sort))
  colnames(sorted_ranks) <- paste0("Rank_", 1:5)
  
  sorted_suit_counts <- t(apply(suit_mat, 1, function(suits) {
    sort(tabulate(as.integer(suits), nbins = 4), decreasing = TRUE)
  }))
  colnames(sorted_suit_counts) <- paste0("SuitCount_", 1:4)
  
  features <- as.data.frame(cbind(sorted_ranks, sorted_suit_counts))
  return(features)
}

x_train <- make_features(train_raw)

# Save a small feature preview so the transformation can be checked.
write.csv(head(x_train, 20), "results/engineered_feature_preview.csv", row.names = FALSE)

# Introducing Metric and validation  functions

class_levels <- levels(y_train)

# Compute class-wise and macro-averaged metrics. Macro averages give each class equal importance, unlike accuracy which is dominated by common hands.
calculate_metrics <- function(truth, predicted, levels = class_levels) {
  truth <- factor(truth, levels = levels)
  predicted <- factor(predicted, levels = levels)
  cm <- table(Actual = truth, Predicted = predicted)
  
  tp <- diag(cm)
  actual_n <- rowSums(cm)
  predicted_n <- colSums(cm)
  recall <- ifelse(actual_n == 0, 0, tp / actual_n)
  precision <- ifelse(predicted_n == 0, 0, tp / predicted_n)
  f1 <- ifelse((precision + recall) == 0, 0,
               2 * precision * recall / (precision + recall))
  
  data.frame(
    Accuracy = sum(tp) / sum(cm),
    Balanced_Accuracy = mean(recall),
    Macro_Precision = mean(precision),
    Macro_Recall = mean(recall),
    Macro_F1 = mean(f1)
  )
}

# Construct stratified folds so that each fold contains examples from all four target groups. The rarest group still has over 700 observations in training.
make_stratified_folds <- function(y, k = 5) {
  fold_id <- rep(NA_integer_, length(y))
  for (lev in levels(y)) {
    ids <- sample(which(y == lev))
    assignments <- rep(seq_len(k), length.out = length(ids))
    fold_id[ids] <- sample(assignments)
  }
  fold_id
}

# Apply training-fold means and standard deviations to both training and new observations.
scale_using_training <- function(x_fit, x_new) {
  centre <- colMeans(x_fit)
  spread <- apply(x_fit, 2, sd)
  spread[is.na(spread) | spread == 0] <- 1
  fit_scaled <- sweep(sweep(x_fit, 2, centre, "-"), 2, spread, "/")
  new_scaled <- sweep(sweep(x_new, 2, centre, "-"), 2, spread, "/")
  list(fit = fit_scaled, new = new_scaled, centre = centre, spread = spread)
}

# Helper for converting a matrix of class probabilities into the most likely
# class, keeping the factor level order fixed.
probabilities_to_class <- function(probabilities) {
  class_levels[max.col(as.matrix(probabilities), ties.method = "first")]
}

# Calculate inverse-frequency weights from the training part of a fold.
# Equal total class weight helps prevent the majority classes from dominating.
make_class_weights <- function(y) {
  counts <- table(factor(y, levels = class_levels))
  w <- length(y) / (length(class_levels) * as.numeric(counts))
  names(w) <- class_levels
  w
}

# FIve-fold Cross-Validation

# The following settings are pre-specified, moderate model configurations.
# Cross-validation assesses how they generalised. The independent official test sample is reserved for the final comparison.

cv_folds <- 5
fold_id <- make_stratified_folds(y_train, k = cv_folds)

model_names <- c(
  "Penalised multinomial logistic regression",
  "Radial SVM",
  "Random forest",
  "Multilayer perceptron"
)

oof_predictions <- setNames(
  lapply(model_names, function(x) rep(NA_character_, length(y_train))),
  model_names
)

for (fold in seq_len(cv_folds)) {
  cat("\nCross-validation fold", fold, "of", cv_folds, "\n")
  fit_index <- which(fold_id != fold)
  valid_index <- which(fold_id == fold)
  
  x_fit <- as.matrix(x_train[fit_index, , drop = FALSE])
  x_valid <- as.matrix(x_train[valid_index, , drop = FALSE])
  y_fit <- droplevels(y_train[fit_index])
  y_valid <- y_train[valid_index]
  weights_fold <- make_class_weights(y_fit)
  observation_weights <- as.numeric(weights_fold[as.character(y_fit)])
 
   # Multinomial logistic regression with ridge penalty. The multinomial family models all four class probabilities jointly. alpha=0 applies an L2 (ridge) penalty to reduce coefficient variance.
  
  logistic_fit <- glmnet::glmnet(
    x = x_fit,
    y = y_fit,
    family = "multinomial",
    alpha = 0,
    lambda = 0.05,
    weights = observation_weights,
    standardize = TRUE,
    type.multinomial = "ungrouped"
  )
  logistic_pred <- predict(
    logistic_fit, newx = x_valid, s = 0.05, type = "class"
  )
  oof_predictions[[1]][valid_index] <- as.character(as.vector(logistic_pred))
  
  # Radial-basis support vector machine.
  # Scaling is fitted only on the current training fold. C controls the cost assigned to margin violations and gamma controls the radial kernel width.
  svm_scaled <- scale_using_training(x_fit, x_valid)
  svm_fit <- e1071::svm(
    x = svm_scaled$fit,
    y = y_fit,
    type = "C-classification",
    kernel = "radial",
    cost = 2,
    gamma = 1 / ncol(x_fit),
    class.weights = weights_fold,
    scale = FALSE
  )
  svm_pred <- predict(svm_fit, svm_scaled$new)
  oof_predictions[[2]][valid_index] <- as.character(svm_pred)
  
  # Random forest.
  # Each tree is grown from a bootstrap sample; mtry=3 random predictors are considered at each split. Probability output makes class selection clear.
 
   rf_fit_data <- data.frame(target = y_fit, x_fit, check.names = FALSE)
  rf_fit <- ranger::ranger(
    dependent.variable.name = "target",
    data = rf_fit_data,
    num.trees = 500,
    mtry = 3,
    min.node.size = 2,
    importance = "impurity",
    probability = TRUE,
    class.weights = weights_fold,
    seed = 121205 + fold
  )
  rf_prob <- predict(rf_fit, data = data.frame(x_valid))$predictions
  rf_pred <- probabilities_to_class(rf_prob)
  oof_predictions[[3]][valid_index] <- rf_pred
  
  # Multilayer perceptron (deep learning).
  # Two hidden layers (64 and 32 ReLU units) are followed by a four-unit softmax output. Dropout and early stopping are used to reduce overfitting.
  
  nn_scaled <- scale_using_training(x_fit, x_valid)
  keras3::set_random_seed(121205 + fold)
  nn_model <- keras3::keras_model_sequential(input_shape = c(ncol(x_fit))) |>
    keras3::layer_dense(units = 64, activation = "relu",
                        kernel_regularizer = keras3::regularizer_l2(0.0001)) |>
    keras3::layer_dropout(rate = 0.20) |>
    keras3::layer_dense(units = 32, activation = "relu") |>
    keras3::layer_dropout(rate = 0.10) |>
    keras3::layer_dense(units = length(class_levels), activation = "softmax")
  
  nn_model |> keras3::compile(
    optimizer = keras3::optimizer_adam(learning_rate = 0.001),
    loss = "sparse_categorical_crossentropy",
    metrics = "accuracy"
  )
  
  nn_history <- nn_model |> keras3::fit(
    x = nn_scaled$fit,
    y = as.integer(y_fit) - 1L,
    sample_weight = observation_weights,
    validation_split = 0.15,
    epochs = 80,
    batch_size = 128,
    callbacks = list(keras3::callback_early_stopping(
      monitor = "val_loss", patience = 8, restore_best_weights = TRUE
    )),
    verbose = 0
  )
  
  nn_prob <- predict(nn_model, nn_scaled$new, verbose = 0)
  nn_pred <- probabilities_to_class(nn_prob)
  oof_predictions[[4]][valid_index] <- nn_pred
  
  cat("  completed fold", fold, "\n")
}
  
# Summarising pooled out-of-fold predictions.
cv_metrics <- do.call(rbind, lapply(seq_along(model_names), function(i) {
  row <- calculate_metrics(y_train, factor(oof_predictions[[i]], levels = class_levels))
  row$Model <- model_names[i]
  row
}))
cv_metrics <- cv_metrics[, c("Model", "Accuracy", "Balanced_Accuracy",
                             "Macro_Precision", "Macro_Recall", "Macro_F1")]
print(cv_metrics)
write.csv(cv_metrics, "results/cross_validation_metrics.csv", row.names = FALSE)  
  

# Fitting models on training data 


x_all <- as.matrix(x_train)
y_all <- y_train
class_weights_all <- make_class_weights(y_all)
obs_weights_all <- as.numeric(class_weights_all[as.character(y_all)])

# Final multinomial ridge logistic regression.
final_logistic <- glmnet::glmnet(
  x = x_all, y = y_all, family = "multinomial",
  alpha = 0, lambda = 0.05, weights = obs_weights_all,
  standardize = TRUE, type.multinomial = "ungrouped"
)

# Final SVM, with scaling parameters estimated on all training observations.
final_svm_scaled <- scale_using_training(x_all, x_all)
final_svm <- e1071::svm(
  x = final_svm_scaled$fit,
  y = y_all,
  type = "C-classification",
  kernel = "radial",
  cost = 2,
  gamma = 1 / ncol(x_all),
  class.weights = class_weights_all,
  scale = FALSE
)

# Final random forest.
final_rf_data <- data.frame(target = y_all, x_all, check.names = FALSE)
final_rf <- ranger::ranger(
  dependent.variable.name = "target",
  data = final_rf_data,
  num.trees = 500,
  mtry = 3,
  min.node.size = 2,
  importance = "permutation",
  probability = TRUE,
  class.weights = class_weights_all,
  seed = 121205
)

# Draw a random sample from the official test file.
set.seed(121205)
test_sample_size <- min(20000, nrow(test_raw))
test_sample_rows <- sample(seq_len(nrow(test_raw)), test_sample_size,
                           replace = FALSE)
test_sample_raw <- test_raw[test_sample_rows, , drop = FALSE]
y_test <- make_grouped_target(test_sample_raw$CLASS)
x_test <- as.matrix(make_features(test_sample_raw))

# Final neural network. The validation_split is used for early stopping only;
# the independent official test sample is not passed to fit().
final_nn_scaled <- scale_using_training(x_all, x_test)
keras3::set_random_seed(121205)
final_nn <- keras3::keras_model_sequential(input_shape = c(ncol(x_all))) |>
  keras3::layer_dense(units = 64, activation = "relu",
                      kernel_regularizer = keras3::regularizer_l2(0.0001)) |>
  keras3::layer_dropout(rate = 0.20) |>
  keras3::layer_dense(units = 32, activation = "relu") |>
  keras3::layer_dropout(rate = 0.10) |>
  keras3::layer_dense(units = length(class_levels), activation = "softmax")

final_nn |> keras3::compile(
  optimizer = keras3::optimizer_adam(learning_rate = 0.001),
  loss = "sparse_categorical_crossentropy",
  metrics = "accuracy"
)

final_nn_history <- final_nn |> keras3::fit(
  x = final_nn_scaled$fit,
  y = as.integer(y_all) - 1L,
  sample_weight = obs_weights_all,
  validation_split = 0.15,
  epochs = 100,
  batch_size = 128,
  callbacks = list(keras3::callback_early_stopping(
    monitor = "val_loss", patience = 10, restore_best_weights = TRUE
  )),
  verbose = 1
)

# Prepare test features using training means and standard deviations.
# Each model now predicts exactly the same held-out observations.
logistic_test_pred <- predict(
  final_logistic,
  newx = x_test,
  s = 0.05,
  type = "class"
)
logistic_test_pred <- factor(as.vector(logistic_test_pred), levels = class_levels)

svm_test_scaled <- scale_using_training(x_all, x_test)
svm_test_pred <- predict(final_svm, svm_test_scaled$new)
svm_test_pred <- factor(svm_test_pred, levels = class_levels)

rf_test_prob <- predict(final_rf, data = as.data.frame(x_test))$predictions
rf_test_pred <- factor(probabilities_to_class(rf_test_prob), levels = class_levels)

nn_test_prob <- predict(final_nn, final_nn_scaled$new, verbose = 0)
nn_test_pred <- factor(probabilities_to_class(nn_test_prob), levels = class_levels)

final_predictions <- list(
  "Penalised multinomial logistic regression" = logistic_test_pred,
  "Radial SVM" = svm_test_pred,
  "Random forest" = rf_test_pred,
  "Multilayer perceptron" = nn_test_pred
)

final_metrics <- do.call(rbind, lapply(names(final_predictions), function(nm) {
  out <- calculate_metrics(y_test, final_predictions[[nm]])
  out$Model <- nm
  out
}))
final_metrics <- final_metrics[, c("Model", "Accuracy", "Balanced_Accuracy",
                                   "Macro_Precision", "Macro_Recall", "Macro_F1")]
print(final_metrics)
write.csv(final_metrics, "results/official_test_metrics.csv", row.names = FALSE)  
  
# Confusion matrix and bootstrap intervals  
  
for (nm in names(final_predictions)) {
  safe_name <- gsub("[^A-Za-z0-9]+", "_", nm)
  cm <- table(
    Actual = factor(y_test, levels = class_levels),
    Predicted = factor(final_predictions[[nm]], levels = class_levels)
  )
  write.csv(as.data.frame.matrix(cm),
            paste0("results/confusion_matrix_", safe_name, ".csv"))
}

# Paired bootstrap: resample test observations with replacement and recalculate macro-F1.
set.seed(121205)
B <- 300
bootstrap_macro_f1 <- matrix(NA_real_, nrow = B, ncol = length(final_predictions))
colnames(bootstrap_macro_f1) <- names(final_predictions)

for (b in seq_len(B)) {
  boot_index <- sample(seq_along(y_test), length(y_test), replace = TRUE)
  for (j in seq_along(final_predictions)) {
    boot_metrics <- calculate_metrics(
      y_test[boot_index], final_predictions[[j]][boot_index]
    )
    bootstrap_macro_f1[b, j] <- boot_metrics$Macro_F1
  }
}

bootstrap_intervals <- data.frame(
  Model = colnames(bootstrap_macro_f1),
  Lower_95 = apply(bootstrap_macro_f1, 2, quantile, probs = 0.025,
                   na.rm = TRUE),
  Upper_95 = apply(bootstrap_macro_f1, 2, quantile, probs = 0.975,
                   na.rm = TRUE)
)
write.csv(bootstrap_intervals, "results/bootstrap_macro_f1_intervals.csv",
          row.names = FALSE)
print(bootstrap_intervals)  
  
# Plots !

metrics_long <- rbind(
  data.frame(Model = final_metrics$Model, Metric = "Accuracy",
             Value = final_metrics$Accuracy),
  data.frame(Model = final_metrics$Model, Metric = "Balanced accuracy",
             Value = final_metrics$Balanced_Accuracy),
  data.frame(Model = final_metrics$Model, Metric = "Macro-F1",
             Value = final_metrics$Macro_F1)
)

p_metrics <- ggplot(metrics_long, aes(x = Model, y = Value, fill = Metric)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  coord_cartesian(ylim = c(0, 1)) +
  labs(title = "Final classification performance",
       x = NULL, y = "Score", fill = NULL) +
  theme_minimal(base_size = 11) +
  theme(axis.text.x = element_text(angle = 20, hjust = 1),
        legend.position = "bottom")
ggsave("results/model_performance_comparison.png", p_metrics,
       width = 9, height = 5, dpi = 300)

# Variable importance is for random forest.
importance_table <- data.frame(
  Feature = names(final_rf$variable.importance),
  Importance = as.numeric(final_rf$variable.importance)
)
importance_table <- importance_table[order(-importance_table$Importance), ]
write.csv(importance_table, "results/random_forest_variable_importance.csv",
          row.names = FALSE)

p_importance <- ggplot(importance_table,
                       aes(x = reorder(Feature, Importance), y = Importance)) +
  geom_col(fill = "#315A7D") +
  coord_flip() +
  labs(title = "Random forest permutation importance",
       x = NULL, y = "Importance") +
  theme_minimal(base_size = 11)
ggsave("results/random_forest_variable_importance.png", p_importance,
       width = 7, height = 5, dpi = 300)

# Save the training history for the MLP so the learning process can be reviewed.
tryCatch({
  history_df <- as.data.frame(final_nn_history)
  write.csv(history_df, "results/neural_network_training_history.csv",
            row.names = FALSE)
  p_history <- ggplot(history_df, aes(x = seq_len(nrow(history_df)), y = loss)) +
    geom_line(color = "#315A7D") +
    labs(title = "Neural network training loss",
         x = "Epoch", y = "Training loss") +
    theme_minimal(base_size = 11)
  ggsave("results/neural_network_training_loss.png", p_history,
         width = 7, height = 4.5, dpi = 300)
}, error = function(e) {
  message("Training history plot was not created: ", e$message)
})

# Save the class counts for the random official test sample.
test_sample_counts <- as.data.frame(table(y_test))
names(test_sample_counts) <- c("Hand_group", "Count")
test_sample_counts$Percentage <- 100 * test_sample_counts$Count / sum(test_sample_counts$Count)
write.csv(test_sample_counts, "results/official_test_sample_distribution.csv",
          row.names = FALSE)
# Edit as of 3/12



  
  
  
  
  

