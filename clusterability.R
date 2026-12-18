# Run clusterabilitytest() (R package `clusterability`, Neville et al. 2026) once per row of a table.
# Called from Python by `clusterability_tests` in functions.py:
#   Rscript clusterability.R data.csv runs.csv results.csv
# data.csv:    the data, numeric columns only, one row per observation.
# runs.csv:    one row per run; the columns are arguments of clusterabilitytest(). An empty cell = argument not given.
# results.csv: runs.csv + statistic, p_value, message (from R), version (of the package).

library(clusterability)
# The package replaces an invalid argument by its default value and only warns: turn warnings into errors.
options(warn = 2)

paths <- commandArgs(trailingOnly = TRUE)
x <- read.csv(paths[1])
runs <- read.csv(paths[2], na.strings = c("", "NA"))

run_test <- function(i) {
  arguments <- Filter(function(value) !is.na(value), as.list(runs[i, , drop = FALSE]))
  messages <- character()
  result <- withCallingHandlers(
    do.call(clusterabilitytest, c(list(data = quote(x)), arguments)),
    message = function(m) {
      messages <<- c(messages, trimws(conditionMessage(m)))
      invokeRestart("muffleMessage")
    }
  )
  data.frame(
    runs[i, , drop = FALSE],
    statistic = if (result$arglist$test == "DIP") result$dipstatistic else result$critbw,
    p_value = result$pvalue,
    message = paste(messages, collapse = " | "),
    version = as.character(packageVersion("clusterability"))
  )
}

write.csv(do.call(rbind, lapply(seq_len(nrow(runs)), run_test)), paths[3], row.names = FALSE, na = "")
