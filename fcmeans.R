#!/usr/bin/env Rscript

# Fuzzy C-Means clustering for one variable, driven by
# data/config/config_fcm.yml.
#
# Two phases:
#   1. optimization: true  -> sweep centres_min..centres_max, write
#      dfMeanMemb.csv, an elbow plot, and one boxplot per k. Pick a cluster
#      count from these, record it under chosen_classes in the config.
#   2. optimization: false -> fit once with chosen_classes[varname], write
#      <varname>_fcm.csv and a per-cluster boxplot.
#
# This script processes ONE varname per invocation. The varname comes from
# either the --varname CLI flag, or (when the flag is absent and the config
# lists exactly one varname) the config. run_parallel.py drives the list.
#
# Refs:
#   FCM: https://cran.r-project.org/web/packages/ppclust/vignettes/fcm.html

# Make any unhandled error exit non-zero. Without this, parallel subprocess
# runs can return 0 even when an error fired, masking partial failures.
options(show.error.locations = TRUE)
options(error = function() {
  traceback(2)
  quit(save = "no", status = 1, runLast = FALSE)
})

# Skip install.packages(). Concurrent installs on Windows cause 00LOCK
# contention and silent half-failures. Packages must already be installed.
library(ppclust)
library(factoextra)
library(cluster)
library(fclust)
library("FactoMineR")
library(ggplot2)
library(tidyr)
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
  "/data/config/config_fcm.yml",
  "./data/config/config_fcm.yml"
)
if (!is.null(script_dir)) {
  config_candidates <- c(config_candidates,
                         file.path(script_dir, "data/config/config_fcm.yml"))
}
config_file <- NULL
for (cand in config_candidates) {
  if (file.exists(cand)) { config_file <- cand; break }
}
if (is.null(config_file)) {
  stop("Could not locate config_fcm.yml. Searched:\n  ",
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
  varname <- cfg$varname    # backward compat
} else {
  stop("no varname found: provide --varname or set varnames in config_fcm.yml")
}
cat('processing varname:', varname, '\n')

# --- shared settings --------------------------------------------------------
data_path        <- cfg$data_path
out_path         <- cfg$out_path
filename         <- cfg$filename
optimization_fcm <- isTRUE(cfg$optimization)
centres_min      <- cfg$centres_min
centres_max      <- cfg$centres_max
nstart           <- if (!is.null(cfg$nstart)) cfg$nstart else 5
seed             <- if (!is.null(cfg$seed))   cfg$seed   else 42

# Per-varname output subfolder. All FCM artifacts for this varname land here
# (data/out_fcm/<varname>/) so parallel runs don't clobber each other and
# so each variable's outputs stay grouped.
var_out_path <- file.path(out_path, varname)

set.seed(seed)
cat('Random seed:', seed, '\n')

ifelse(!dir.exists(var_out_path),
       dir.create(var_out_path, recursive = TRUE),
       "Directory Exists")

main_file <- file.path(data_path, filename)
data <- read.csv(main_file)

# Variables fed to FCM. Currently a single column (the target).
x <- data[c(varname)]


# --- helper: ordered boxplot -----------------------------------------------
# Reorders cluster levels by ascending median of `value` so adjacent boxes
# are visually comparable. Saves the plot to disk and returns silently.
make_ordered_boxplot <- function(data_fcm, x_cols, class_column,
                                 varname, k, out_file) {
  data_long <- pivot_longer(data_fcm,
                            cols = all_of(x_cols),
                            names_to  = "proportion",
                            values_to = "value")
  # Order clusters by median of value (single-column case: equivalent to
  # ordering by median target value within each cluster).
  medians <- tapply(data_long$value,
                    data_long[[class_column]],
                    median, na.rm = TRUE)
  ord <- names(sort(medians))
  data_long[[class_column]] <- factor(data_long[[class_column]], levels = ord)

  p <- ggplot(data_long,
              aes(x = .data[[class_column]],
                  y = value,
                  fill = proportion)) +
    geom_boxplot() +
    labs(x = paste("Cluster (ordered by median", varname, ")"),
         y = varname,
         title = paste0("FCM clusters of ", varname, " (k = ", k, ")"),
         fill = "Variable") +
    theme_light() +
    theme(panel.background = element_rect(fill = "white", color = NA),
          plot.background  = element_rect(fill = "white", color = NA))
  ggsave(filename = out_file, plot = p,
         width = 8, height = 6, dpi = 300)
}


# ============================================================================
# Phase 1: optimization sweep
# ============================================================================
if (optimization_fcm) {

  centres      <- centres_min:centres_max
  metrics      <- c('Metrics')
  meanMembList <- c('mean membership')
  medMembList  <- c('median membership')

  dfMeanMemb <- setNames(
    data.frame(matrix(ncol = length(c(metrics, centres)), nrow = 1)),
    c(metrics, centres))

  elbow_records <- vector("list", length(centres))
  # Track per-cluster observation counts for each k. Written out as
  # <varname>_cluster_sizes.csv after the loop so the numeric k-picker
  # can enforce C1 (no degenerate clusters) without needing vision.
  cluster_size_records <- vector("list", length(centres))
  class_column <- paste0(varname, "_fcm_class")

  for (idx in seq_along(centres)) {
    i <- centres[idx]
    cat('number of centres = ', i, '\n')
    res.fcm <- fcm(x, centers = i, nstart = nstart)
    maxMembVector <- apply(res.fcm$u, 1, max, na.rm = TRUE)
    meanMemb <- mean(maxMembVector)
    medMemb  <- median(maxMembVector)
    meanMembList <- c(meanMembList, as.double(meanMemb))
    medMembList  <- c(medMembList,  as.double(medMemb))
    elbow_records[[idx]] <- data.frame(n_classes   = i,
                                       mean_memb   = meanMemb,
                                       median_memb = medMemb)
    cat('mean membership:', meanMemb,
        '  \\  median membership:', medMemb, '\n---------\n\n')

    # Per-k boxplot, ordered by median target value.
    data_fcm <- cbind(data, fcm_class = res.fcm$cluster)
    names(data_fcm)[ncol(data_fcm)] <- class_column
    box_file <- file.path(var_out_path,
                          paste0(varname, "_fcm_class_", i, ".png"))
    make_ordered_boxplot(data_fcm, colnames(x), class_column,
                         varname, i, box_file)
    cat('wrote boxplot to', box_file, '\n')

    # Record per-cluster observation counts at this k. Long-format
    # rows: k, cluster_id, n. The numeric picker uses min(n) per k to
    # enforce C1 (no degenerate clusters).
    cluster_counts <- table(res.fcm$cluster)
    cluster_size_records[[idx]] <- data.frame(
      k          = i,
      cluster_id = as.integer(names(cluster_counts)),
      n          = as.integer(cluster_counts)
    )
  }

  dfMeanMemb <- rbind(dfMeanMemb, meanMembList, medMembList)
  dfMeanMemb <- dfMeanMemb[-1, ]
  print(dfMeanMemb)
  write.csv(dfMeanMemb,
            file.path(var_out_path, paste0(varname, '_dfMeanMemb.csv')),
            row.names = FALSE)

  # --- elbow plot ---------------------------------------------------------
  elbow_df <- do.call(rbind, elbow_records)
  elbow_long <- pivot_longer(elbow_df,
                             cols = c("mean_memb", "median_memb"),
                             names_to  = "metric",
                             values_to = "membership")
  p_elbow <- ggplot(elbow_long,
                    aes(x = n_classes, y = membership,
                        color = metric, group = metric)) +
    geom_line() +
    geom_point(size = 2) +
    scale_x_continuous(breaks = centres) +
    labs(x = "Number of clusters",
         y = "Max membership across observations",
         title = paste("FCM optimization sweep:", varname),
         color = "Metric") +
    theme_minimal() +
    theme(panel.background = element_rect(fill = "white", color = NA),
          plot.background  = element_rect(fill = "white", color = NA))

  elbow_file <- file.path(var_out_path, paste0(varname, '_fcm_elbow.png'))
  ggsave(filename = elbow_file, plot = p_elbow,
         width = 8, height = 6, dpi = 300)
  cat('wrote elbow plot to', elbow_file, '\n')

  # --- cluster sizes csv -------------------------------------------------
  cluster_sizes_df <- do.call(rbind, cluster_size_records)
  cluster_sizes_file <- file.path(var_out_path,
                                  paste0(varname, '_cluster_sizes.csv'))
  write.csv(cluster_sizes_df, cluster_sizes_file, row.names = FALSE)
  cat('wrote cluster sizes to', cluster_sizes_file, '\n')
}


# ============================================================================
# Phase 2: final fit
# ============================================================================
if (!optimization_fcm) {

  # Look up chosen k for this varname.
  chosen <- cfg$chosen_classes
  if (is.null(chosen) || is.null(chosen[[varname]])) {
    stop(sprintf(
      "chosen_classes has no entry for '%s'. Add one to config_fcm.yml.",
      varname))
  }
  final_n_classes <- chosen[[varname]]
  cat('using final_n_classes:', final_n_classes, '\n')

  res.fcm   <- fcm(x, centers = final_n_classes, nstart = nstart)
  fcm_class <- res.fcm$cluster

  data_fcm <- cbind(data, fcm_class)
  class_column <- paste0(varname, "_fcm_class")
  names(data_fcm)[ncol(data_fcm)] <- class_column

  out_csv <- file.path(var_out_path, paste0(varname, '_fcm.csv'))
  write.csv(data_fcm, out_csv, row.names = FALSE)
  cat('wrote clustered data to', out_csv, '\n')

  box_file <- file.path(var_out_path,
                        paste0(varname, "_fcm_class_",
                               final_n_classes, ".png"))
  make_ordered_boxplot(data_fcm, colnames(x), class_column,
                       varname, final_n_classes, box_file)
  cat('wrote boxplot to', box_file, '\n')
}
