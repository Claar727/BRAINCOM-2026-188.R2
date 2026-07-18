library(tidyverse)
library(car)

# This function uses leverage and Cook's distance values to identify potential
# model outliers. It then re-runs the model excluding each one of these 
# observations at a time. If the removal of the single point results in a 
# change in the significance of any model terms or optionally a specific term
# set by the term_of_interest argument, then it is labeled a 'singleton'.
# The function returns a tibble with the columns 'record_id', 'outlier', and 
# 'singleton'

analyze_outliers <- function(create_lm_mod_res,
                             alpha = 0.05,
                             anova_ss_type,
                             term_of_interest = NULL) {
  
  # Extract the augmented model data frame and the fitted lm object
  # from the input list.
  df <- create_lm_mod_res$mod_aug
  mod_full <- create_lm_mod_res$lm_mod
  
  # N = number of observations in the model
  N <- nrow(df)
  
  # k = number of estimated regression coefficients
  k <- length(coef(mod_full))
  
  # Cook's distance cutoff based on the median of an F distribution
  # leverage (.hat) cutoff based on model size and sample size
  cooks_cutoff <- qf(0.5, k, N - k)
  hat_cutoff   <- (2 * (k + 1)) / N
  
  # Any record exceeding either cutoff is flagged as an outlier candidate.
  # Pull just the record_id values for those rows.
  outlier_ids <- df %>%
    filter(.hat >= hat_cutoff | .cooksd >= cooks_cutoff) %>%
    pull(record_id)
  
  # Compute the ANOVA table for the full model.
  # Remove the intercept and residual rows because we only care about
  # whether model terms of interest change significance.
  # Then convert p-values to a TRUE/FALSE significance flag.
  orig_anova <- car::Anova(mod_full, type = anova_ss_type) %>%
    broom::tidy() %>%
    filter(!term %in% c("(Intercept)", "Residuals")) %>%
    mutate(sig_orig = p.value < alpha) %>%
    select(term, sig_orig)
  
  # A "singleton" here means:
  # removing just this one record changes the significance status
  # of at least one model term (or of term_of_interest, if supplied).
  check_singleton <- function(id) {
    
    # Remove the current record_id from the data
    df_sub <- df %>%
      filter(record_id != id)
    
    # Refit the same model formula on the reduced data set
    mod <- lm(formula(mod_full), data = df_sub)
    
    # Compute the reduced-model ANOVA and create significance flags
    new_anova <- car::Anova(mod, type = anova_ss_type) %>%
      broom::tidy() %>%
      filter(!term %in% c("(Intercept)", "Residuals")) %>%
      mutate(sig_new = p.value < alpha) %>%
      select(term, sig_new)
    
    # Join reduced-model significance to full-model significance
    # so each term can be compared directly.
    comp <- left_join(new_anova, orig_anova, by = "term") %>%
      mutate(sig_change = sig_new != sig_orig)
    
    # If the user supplied a specific term of interest, only test whether
    # that term changed significance.
    if (!is.null(term_of_interest)) {
      comp <- comp %>% filter(term == term_of_interest)
    }
    
    # Return TRUE if removing this one record changed significance
    # for any relevant term.
    any(comp$sig_change, na.rm = TRUE)
  }
  
  # Apply the singleton check to each outlier candidate.
  # Keep only the record_ids where the result is TRUE.
  singletons <- outlier_ids[
    purrr::map_lgl(outlier_ids, check_singleton)
  ]
  
  # Keep one row per record_id and add two logical columns:
  # - outlier: whether the record_id was flagged by leverage/Cook's D
  # - singleton: whether removing that one observation changes significance
  outlier_df <- df %>%
    mutate(
      outlier = record_id %in% outlier_ids,
      singleton = record_id %in% singletons
    ) %>%
    select(record_id, outlier, singleton) %>%
    arrange(record_id)
  
  return(outlier_df)
}