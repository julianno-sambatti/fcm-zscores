#!/usr/bin/env Rscript

# LDA over FCM clusters for one varname, driven by data/config/config_lda.yml.
#
# Reads <varname>_fcm.csv and new_VARX_<varname>.csv, fits LDA against
# <varname>_fcm_class on the X-flagged predictors, and writes:
#   - <varname>_lda.csv          (scaling coefficients matrix)
#   - <varname>_lda_LD1_LD2.png  (LD1 vs LD2 scatter, colored by cluster)
#   - <varname>_lda_LD2_LD3.png  (LD2 vs LD3 scatter, colored by cluster)
#
# The 70/30 split is diagnostic only -- the saved coefficients come from a
# refit on the full dataset.

options(show.error.locations = TRUE)
options(error = function() {
  traceback(2)
  quit(save = "no", status = 1, runLast = FALSE)
})

library(MASS)
library(ggplot2)
library(dplyr)
library(yaml)

# --- locate self, cwd to project root ---------------------------------------
resolve_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("--file=", args, value = TRUE)
  if (length(file_arg) > 0) {
    return(dirname(normalizePath(sub("--file=", "", file_arg[1]))))
  }
  if (requireNamespace("rstudioapi", quietly = TRUE) &&
      rstudioapi::isAvailable()) {
    src <- tryCatch(rstudioapi::getSourceEditorContext()$path,
                    error = function(e) NULL)
    if (!is.null(src) && nchar(src) > 0) {
      return(dirname(normalizePath(src)))
    }
  }
  return(NULL)
}

script_dir <- resolve_script_dir()
if (!is.null(script_dir)) {
  setwd(script_dir)
  cat('cwd set to', getwd(), '\n')
}

# --- CLI parsing ------------------------------------------------------------
parse_cli_varname <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  i <- 1
  while (i <= length(args)) {
    if (args[i] == "--varname" && i < length(args)) {
      return(args[i + 1])
    }
    i <- i + 1
  }
  return(NULL)
}
cli_varname <- parse_cli_varname()

# --- config -----------------------------------------------------------------
config_candidates <- c(
  "/data/config/config_lda.yml",
  "./data/config/config_lda.yml"
)
if (!is.null(script_dir)) {
  config_candidates <- c(config_candidates,
                         file.path(script_dir, "data/config/config_lda.yml"))
}
config_file <- NULL
for (cand in config_candidates) {
  if (file.exists(cand)) { config_file <- cand; break }
}
if (is.null(config_file)) {
  stop("Could not locate config_lda.yml. Searched:\n  ",
       paste(config_candidates, collapse = "\n  "))
}
cat('reading config from', config_file, '\n')
cfg <- yaml.load_file(config_file)

# --- pick varname -----------------------------------------------------------
if (!is.null(cli_varname)) {
  varname <- cli_varname
} else if (!is.null(cfg$varnames) && length(cfg$varnames) == 1) {
  varname <- cfg$varnames[[1]]
} else if (!is.null(cfg$varnames) && length(cfg$varnames) > 1) {
  stop("config has multiple varnames; pass --varname <X> or use run_parallel.py")
} else if (!is.null(cfg$varname)) {
  varname <- cfg$varname
} else {
  stop("no varname found: provide --varname or set varnames in config_lda.yml")
}
cat('processing varname:', varname, '\n')

# --- shared settings --------------------------------------------------------
input_path   <- cfg$input_path
out_fcm_path <- file.path(cfg$out_fcm_path, varname)
lda_path     <- file.path(cfg$lda_path,     varname)
train_frac   <- if (!is.null(cfg$train_frac)) cfg$train_frac else 0.7
seed         <- if (!is.null(cfg$seed))       cfg$seed       else 1

fcm_class_name <- paste0(varname, "_fcm_class")
var_file       <- paste0("new_VARX_", varname, ".csv")
fcm_file       <- paste0(varname, "_fcm.csv")

ifelse(!dir.exists(file.path(lda_path)),
       dir.create(file.path(lda_path), recursive = TRUE),
       "Directory Exists")

# --- load data and predictor list -------------------------------------------
fcm_path  <- file.path(out_fcm_path, fcm_file)
varx_path <- file.path(input_path,   var_file)

if (!file.exists(fcm_path)) {
  stop(sprintf(
    "FCM output not found for '%s' at: %s\n  Run FCM final-fit first (optimization: false in config_fcm.yml).",
    varname, fcm_path))
}
if (!file.exists(varx_path)) {
  stop(sprintf(
    "VARX file not found for '%s' at: %s\n  Either create %s or remove '%s' from varnames.",
    varname, varx_path, var_file, varname))
}

data <- read.csv(fcm_path)
vars <- read.csv(varx_path)

x_vars <- as.vector(vars$varName[vars$IO == 'X'])
missing_vars <- setdiff(x_vars, colnames(data))
if (length(missing_vars) > 0) {
  cat(sprintf("WARNING: %d X-flagged predictor(s) in %s not in %s, dropping:\n  %s\n",
              length(missing_vars), var_file, fcm_file,
              paste(missing_vars, collapse = ", ")))
  x_vars <- intersect(x_vars, colnames(data))
}
if (length(x_vars) == 0) {
  stop(sprintf("No X-flagged predictors in %s match columns in %s -- aborting.",
               var_file, fcm_file))
}
list_vars <- c(x_vars, fcm_class_name)
x <- data %>% select(all_of(list_vars))

# --- drop rows with any NA --------------------------------------------------
n_before <- nrow(x)
x <- na.omit(x)
n_after  <- nrow(x)
if (n_before != n_after) {
  cat('dropped', n_before - n_after, 'rows containing NA values (',
      n_after, 'rows remaining)\n')
}

# --- diagnostic train/test split --------------------------------------------
set.seed(seed)
sample <- sample(c(TRUE, FALSE), nrow(x),
                 replace = TRUE,
                 prob    = c(train_frac, 1 - train_frac))
train <- x[sample, ]
test  <- x[!sample, ]

# --- drop predictors that lda() would reject as constant within groups -----
# Match MASS::lda's exact check: pooled-within-group SD < tol (default 1e-4).
# For each predictor, subtract the group mean from each row, then take the
# SD of the residuals. If below tol in either the full data OR the train
# subset, drop it (so both diag_model and the final model are safe).
LDA_TOL <- 1e-4
is_low_pooled_sd <- function(col, df) {
  gm <- ave(df[[col]], df[[fcm_class_name]],
            FUN = function(z) mean(z, na.rm = TRUE))
  resid <- df[[col]] - gm
  pooled_sd <- sqrt(var(resid, na.rm = TRUE))
  is.na(pooled_sd) || pooled_sd < LDA_TOL
}
predictor_cols <- setdiff(colnames(x), fcm_class_name)
constant_predictors <- predictor_cols[
  vapply(predictor_cols,
         function(c) is_low_pooled_sd(c, x) || is_low_pooled_sd(c, train),
         logical(1))
]
if (length(constant_predictors) > 0) {
  cat(sprintf(
    "WARNING: %d predictor(s) with pooled-within-group SD below lda()'s tol=%g, dropping:\n  %s\n",
    length(constant_predictors), LDA_TOL,
    paste(constant_predictors, collapse = ", ")))
  x     <- x     %>% select(-all_of(constant_predictors))
  train <- train %>% select(-all_of(constant_predictors))
  test  <- test  %>% select(-all_of(constant_predictors))
}
if (ncol(x) <= 1) {
  stop("No predictors with sufficient within-cluster variance remain -- aborting.")
}

# Warn if any cluster has fewer than 2 train rows (still allowed but ugly).
train_sizes <- table(train[[fcm_class_name]])
tiny <- train_sizes[train_sizes < 2]
if (length(tiny) > 0) {
  cat(sprintf("WARNING: %d cluster(s) have <2 training rows (will hurt the diagnostic):\n  %s\n",
              length(tiny),
              paste(sprintf("class=%s n=%d", names(tiny), as.integer(tiny)),
                    collapse = ", ")))
}

# --- diagnostic fit ---------------------------------------------------------
diag_model <- lda(as.formula(paste(fcm_class_name, "~ .")), data = train)
predicted  <- predict(diag_model, test)
acc <- mean(predicted$class == test[[fcm_class_name]])
cat('test accuracy:', acc, '\n')

# --- final model: full-data fit ---------------------------------------------
model <- lda(as.formula(paste(fcm_class_name, "~ .")), data = x)

# --- plots ------------------------------------------------------------------
ld_scores  <- predict(model)$x
n_lds      <- ncol(ld_scores)
lda_plot   <- cbind(x, ld_scores)
lda_plot[[fcm_class_name]] <- factor(lda_plot[[fcm_class_name]])

if (n_lds >= 2) {
  ld1_path <- file.path(lda_path, paste0(varname, '_lda_LD1_LD2.png'))
  p_LD1_LD2 <- ggplot(lda_plot, aes(LD1, LD2, color = .data[[fcm_class_name]])) +
    geom_point() +
    labs(color = fcm_class_name) +
    theme_minimal()
  ggsave(ld1_path, plot = p_LD1_LD2, width = 8, height = 6, dpi = 300)
  cat('wrote', ld1_path, '\n')
}
if (n_lds >= 3) {
  ld2_path <- file.path(lda_path, paste0(varname, '_lda_LD2_LD3.png'))
  p_LD2_LD3 <- ggplot(lda_plot, aes(LD2, LD3, color = .data[[fcm_class_name]])) +
    geom_point() +
    labs(color = fcm_class_name) +
    theme_minimal()
  ggsave(ld2_path, plot = p_LD2_LD3, width = 8, height = 6, dpi = 300)
  cat('wrote', ld2_path, '\n')
}

# --- save scaling coefficients ----------------------------------------------
zscores <- model$scaling
zscores <- cbind(var = rownames(zscores), zscores)
rownames(zscores) <- 1:nrow(zscores)

out_csv <- file.path(lda_path, paste0(varname, '_lda.csv'))
write.csv(zscores, out_csv, row.names = FALSE)
cat('wrote LDA coefficients to', out_csv, '\n')
