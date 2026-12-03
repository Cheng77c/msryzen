# Reference: limma 3.58+, ashr 2.2+ | Verify API if version differs
# Differential protein abundance with limma empirical-Bayes moderation, treat() min-FC, and ashr FC shrinkage.
# At n=3-5 the per-protein variance is unusable raw; trend=TRUE + robust=TRUE moderation is the load-bearing step.
suppressPackageStartupMessages(library(limma))

fit_two_groups <- function(log2_matrix, condition) {
    log2_norm <- normalizeBetweenArrays(log2_matrix, method = "scale")
    design <- model.matrix(~0 + condition)
    colnames(design) <- levels(condition)
    fit <- lmFit(log2_norm, design)
    contrast_matrix <- makeContrasts(Treatment - Control, levels = design)
    fit <- contrasts.fit(fit, contrast_matrix)
    eBayes(fit, trend = TRUE, robust = TRUE)
}

group_labels <- function(control_count, case_count) {
    factor(rep(c("Control", "Treatment"), times = c(control_count, case_count)),
           levels = c("Control", "Treatment"))
}

fit_matrix_from_stdin <- function(control_count) {
    log2_matrix <- as.matrix(read.csv("stdin", header = FALSE, colClasses = "numeric"))
    rownames(log2_matrix) <- seq_len(nrow(log2_matrix))
    condition <- group_labels(control_count, ncol(log2_matrix) - control_count)
    fit <- fit_two_groups(log2_matrix, condition)
    results <- topTable(fit, coef = 1, number = Inf, adjust.method = "BH")
    results$protein_row <- as.integer(rownames(results))
    write.csv(results, stdout(), row.names = FALSE)
}

demo <- function() {
    set.seed(0)
    n_proteins <- 400
    n_true <- 40
    n_per_group <- 4  # small n typical of proteomics: only ~6 residual df before moderation
    lfc_threshold <- log2(1.2)  # 1.2-fold floor; treat tests against this null without double-filter FDR inflation

    # Simulate a log2 intensity matrix: first n_true proteins up in Treatment (0.4 within-group spread, clean demo)
    log2_matrix <- matrix(rnorm(n_proteins * 2 * n_per_group, 20, 0.4), nrow = n_proteins)
    log2_matrix[1:n_true, (n_per_group + 1):(2 * n_per_group)] <-
        log2_matrix[1:n_true, (n_per_group + 1):(2 * n_per_group)] + 1.5
    rownames(log2_matrix) <- sprintf("P%04d", seq_len(n_proteins))

    fit2 <- fit_two_groups(log2_matrix, group_labels(n_per_group, n_per_group))
    results <- topTable(fit2, coef = 1, number = Inf, adjust.method = "BH")
    results$significant <- results$adj.P.Val < 0.05

    # Minimum-fold-change testing: treat()+topTreat(), never topTable(lfc=...) nor a post-hoc volcano double filter
    fit_treat <- treat(fit2, lfc = lfc_threshold)
    treat_results <- topTreat(fit_treat, coef = 1, number = Inf)

    # Fold-change shrinkage for effect-size recovery (report alongside raw logFC; use raw FC for GSEA)
    if (requireNamespace("ashr", quietly = TRUE)) {
        se <- sqrt(fit2$s2.post) * fit2$stdev.unscaled[, 1]
        shrunk <- ashr::ash(fit2$coefficients[, 1], se, mixcompdist = "normal")
        results$logFC_shrunk <- shrunk$result$PosteriorMean[match(rownames(results), rownames(fit2$coefficients))]
    }

    cat("Tested:", nrow(results), "\n")
    cat("Significant (adj.P.Val < 0.05):", sum(results$significant), "\n")
    cat("Pass 1.2-fold treat() (adj.P.Val < 0.05):", sum(treat_results$adj.P.Val < 0.05), "\n")
    print(head(results[order(results$adj.P.Val), c("logFC", "adj.P.Val")]))
}

args <- commandArgs(trailingOnly = TRUE)
if (!length(args)) {
    demo()
} else if (identical(args[[1]], "--fit-matrix")) {
    fit_matrix_from_stdin(as.integer(args[[2]]))
} else {
    # Both entry points use the same argument validation, path guard, and JSON envelope.
    script_arg <- grep("^--file=", commandArgs(), value = TRUE)[[1]]
    script_dir <- dirname(normalizePath(sub("^--file=", "", script_arg)))
    cli <- file.path(script_dir, "differential_abundance.py")
    quit(status = system2("python3", shQuote(c(cli, "--limma", args))))
}
