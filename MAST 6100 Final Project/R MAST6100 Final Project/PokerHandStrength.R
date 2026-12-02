# Poker Hand Strength Project
# How accurately cam different classifications algorithms predict poker hand strength ?
# Models Used:
#  Penalised Multinomial Logistic Regression (GLM)
#  Support Vector Machine (SVM)
#  Random Forest
#  Multilayer pereceptron (Deep Learning)
# 
# Using R Version: R.4.4.2 with additional packages which will be installed below
# Source has 10 classes, as explained further in the report I will be combining the original classes into 4 more broader groups
# Note that the position of the cards in a hand is meaningless and has no effect on the strength of the hand so this script will sort the five ranks and calculate the four suit frequencies.
# The million row test file will not be fully used and I will take a random sample of [20,000] {change if needed} rows to be used for final evalutation so all the models can be comapred on the same observations.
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

Sys.setenv(RETICULATE_PYTHON = "managed")
reticulate::py_require(python_version = ">=3.10,<=3.12")

# Load Keras only after the Python version requirement has been declared.
library(keras3)

# Select TensorFlow as the Keras 3 backend before creating neural networks
# Keras 3 uses reticulate to manage the required Python backend dependencies when they are first needed. The first run therefore needs an internet connection and may take longer while TensorFlow is downloaded

keras3::use_backend("tensorflow")
keras3::set_random_seed(121205)

if (!dir.exists("results")) dir.create("results")

# Importing and checking the data

column_names <- c(
  "S1", "C1", "S2", "C2", "S3", "C3", "S4", "C4", "S5", "C5", "CLASS"
)

training_file <- file.path("data", "poker-hand-training-true.data")
testing_file <- file.path("data", "poker-hand-tresting.data")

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

suit_columns <- paste0("s", 1:5)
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











