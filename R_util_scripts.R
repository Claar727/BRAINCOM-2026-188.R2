# To reduce the number of separate files being uploaded, all R utility scripts
# have been combined into a single file.

##### UTIL FUNCTION TO TIDY DATA FOR ANALYSIS #####
library(tidyverse)

tidy_our_data <- function() {
  
  analysis_data_raw <- read_csv(
    "data/fc_figure_data.csv",
    show_col_types = FALSE
    ) %>% 
    # In case record id gets read in as an int
    mutate(record_id = str_pad(record_id, 3, side = 'left', "0"))
  demo_data <- read_csv(
    "data/demo_data.csv",
    show_col_types = FALSE
    ) %>% 
    # In case record id gets read in as an int
    mutate(record_id = str_pad(record_id, 3, side = 'left', "0")) %>% 
    mutate(education = fct_relevel(education, 
                                   # 'No formal education', # Commented out because no participant had these values
                                   # 'Primary Education',
                                   # 'Secondary Education',
                                   'High School or Equivalent',
                                   'Some College',
                                   "Associate's",
                                   "Bachelor's",
                                   "Master's",
                                   'Doctoral'),
           race = fct_relevel(race, 
                              'White', 
                              'More Than One Race', 
                              'Unknown or Not Reported', 
                              'Black or African American', 
                              'Asian', 
                              'American Indian/Alaska Native'),
           ethnicity = fct_relevel(ethnicity, 
                                   'Not Hispanic or Latino', 
                                   'Hispanic or Latino')
    ) %>% 
    rename(age = health_age)
  
  analysis_data <- analysis_data_raw %>% 
    # I noticed when analyzing the rIC-rSMG finding that two participants in the 
    # mTBI group and one participant in the CON group had very high NSI total 
    # scores these two individuals also had high PCL-5 scores. We decided that 
    # these individuals should be moved into the PTSD+mTBI and PTSD groups 
    # respectively and this will be noted in the manuscript.
    mutate(Group = case_when(record_id == "191" ~ "PTSD",
                             record_id == "203" ~ "PTSD+mTBI",
                             record_id == "240" ~ "PTSD+mTBI",
                             .default = Group)) %>% 
    mutate(
      group_fct = fct_relevel(Group, "CON", "PTSD", "mTBI", "PTSD+mTBI"),
      ramyg_vmpfc_neg_min_neu_pcl5tot = ramyg_vmpfc_neg_pcl5tot - 
        ramyg_vmpfc_neu_pcl5tot,
      ramyg_vmpfc_neg_min_neu_pcl5d = ramyg_vmpfc_neg_pcl5d - 
        ramyg_vmpfc_neu_pcl5d,
      rins_rsmg_neg_min_neu_nsitot = rins_rsmg_neg_nsitot - rins_rsmg_neu_nsitot,
      rins_rsmg_neg_min_neu_nsicog = rins_rsmg_neg_nsicog - rins_rsmg_neu_nsicog) %>% 
    select(-all_of(c("ramyg_vmpfc_neg_pcl5tot", "ramyg_vmpfc_neu_pcl5tot", 
                     "ramyg_vmpfc_neg_pcl5d", "ramyg_vmpfc_neu_pcl5d",
                     "rins_rsmg_neg_nsitot", "rins_rsmg_neu_nsitot",
                     "rins_rsmg_neg_nsicog", "rins_rsmg_neu_nsicog"))) %>% 
    left_join(demo_data, by = 'record_id')
  
  return (analysis_data)
}
###################################################

##### UTIL FUNCTION TO CREATE LINEAR MODEL AND AUGMENT TABLE #####
create_lm_mod <- function(formula,
                          data) {
  
  # Build model
  if (stringr::str_detect(formula, "group_fct1")) {
    lm_mod <- lm(formula = formula,
                 data = data,
                 contrasts = list(group_fct1 = contr.Sum(4)))    
  } else if (stringr::str_detect(formula, "group_fct2")) {
    lm_mod <- lm(formula = formula,
                 data = data,
                 contrasts = list(group_fct2 = contr.Sum(4)))    
  } else {
    lm_mod <- lm(formula = formula,
                 data = data)    
  }

  
  # Get the augment table
  mod_aug <- augment(lm_mod,
                     data = data,
                     se_fit = T)
  
  return(list(
    "lm_mod" = lm_mod,
    "mod_aug" = mod_aug
  ))
  
}
###################################################

##### UTIL FUNCTION TO RUN SHAPIRO-WILKS AND BROWN-FORSYTHE TEST TO CHECK GLM ASSUMPTIONS #####
check_glm_assumptions <- function(mod_aug,
                                  group_var) {
  
  # Run shapiro test to determine normality of residuals distribution
  shapiro_tbl <- tidy(shapiro.test(mod_aug$.resid)) %>% 
    rename("Statistic" = "statistic",
           "p-value" = "p.value") %>% 
    select(-method) %>% 
    kbl(booktabs = T, longtable = T) %>% 
    kable_styling(latex_options = c("striped", "hold_position"))
  
  # If group variable is null run no test
  if (is.null(group_var)) {
    levene_tbl <- NULL
    
    # Else run Brown-Forsythe test
  } else {
    levene_tbl <- tidy(leveneTest(mod_aug$.resid ~ mod_aug[[group_var]])) %>% 
      rename("Statistic" = "statistic",
             "p-value" = "p.value",
             "DoF" = "df",
             "Residual DoF" = "df.residual") %>% 
      kbl(booktabs = T, longtable = T) %>% 
      kable_styling(latex_options = c("striped", "hold_position")) 
  }
  
  return(list(
    "shapiro_tbl" = shapiro_tbl,
    "levene_tbl" = levene_tbl
  ))
}

###################################################

##### UTIL FUNCTION TO GET INFORMATION FROM LINEAR MODEL TO CREATE MODEL DIAGNOSTIC PLOTS #####

get_model_info <- function(formula, data = NULL) {
  if (!inherits(formula, "formula")) {
    stop("`formula` must be an object of class 'formula'.")
  }
  
  # Build model frame (handles NA filtering, transformations, factors, etc.)
  mf <- if (is.null(data)) {
    model.frame(formula)
  } else {
    model.frame(formula, data = data)
  }
  
  # Response variable
  response_name <- as.character(formula[[2]])
  response_vec  <- mf[[response_name]]
  
  response_type <- if (is.factor(response_vec)) "factor" else "continuous"
  
  # Explanatory variables (terms)
  tt <- terms(formula, data = data)
  explanatory_terms <- attr(tt, "term.labels")
  
  # Extract base variables that appear in the model frame
  # (e.g., from g*x1 → c("g", "x1"))
  term_vars <- attr(tt, "variables")
  base_vars <- all.vars(formula)[-1]  # drop response
  
  # For each explanatory term, determine type based on variables inside the term
  explanatory_types <- vapply(
    explanatory_terms,
    function(term) {
      # find which base variables appear in this term
      vars_in_term <- all.vars(as.formula(paste("~", term)))
      
      # Type rules:
      # - If any variable in a term is a factor → treat the term as a factor effect
      # - Otherwise → continuous
      if (any(vapply(vars_in_term, function(v) is.factor(mf[[v]]), logical(1)))) {
        "factor"
      } else {
        "continuous"
      }
    },
    FUN.VALUE = character(1)
  )
  
  model_info <- list(
    response_name    = response_name,
    response_type    = response_type,
    explanatory_vars = explanatory_terms,
    explanatory_types = explanatory_types
  )
  
  return(model_info)
}

###################################################

##### UTIL FUNCTION TO CREATE MODEL DIAGNOSTIC PLOTS #####

create_model_diagnostics_plots <- function(lm_mod,
                                           mod_aug) {
  
  # Create residuals histogram 
  resid_hist <- mod_aug %>% 
    ggplot(aes(.resid)) +
    geom_histogram(bins = 30) +
    labs(
      title = "Histogram of Residuals",
      x = "Count",
      y = "Sample Residuals"
    )      
  
  qq_plot <- mod_aug %>% 
    ggplot(aes(sample = .resid)) +
    stat_qq() +
    stat_qq_line(color = "red", linetype = "dashed") +
    labs(
      title = "QQ Plot of Residuals",
      x = "Theoretical Quantiles",
      y = "Sample Residuals"
    )    
  
  # Get model variable information
  model_info <- get_model_info(formula = formula(lm_mod), 
                               data = mod_aug)  
  
  # Identify categorical explanatory variables
  factor_terms <- names(model_info$explanatory_types[
    model_info$explanatory_types == "factor"
  ])  
  
  # If there is a factor then create the histograms by that factor
  if (length(factor_terms) != 0) {
    
    # Select base variable (not interaction terms)
    # i.e., a factor that appears as a single variable in the model
    base_factor <- factor_terms[factor_terms %in% names(mod_aug)]  
    
    # Get the variable name and symbol(?)
    cat_var <- base_factor[1]
    cat_sym <- sym(cat_var)  
    
    # Create plot
    resid_hists_by_group <- mod_aug %>% 
      ggplot(aes(x = .resid, color = !!cat_sym)) +
      geom_histogram(bins = 30) +
      facet_wrap(vars(!!cat_sym)) +
      labs(
        title = "Histograms of Residuals by Group",
        x = "Residuals",
        y = "Count",
        color = "Group"
      )
  } else {
    resid_hists_by_group <- NULL
  }
  
  return(list(
    "resid_hist" = resid_hist,
    "qq_plot" = qq_plot,
    "resid_hists_by_group" = resid_hists_by_group
  ))
  
}

###################################################

##### UTIL FUNCTION TO IDENTIFY HIGH-LEVERAGE OR HIGH-INFLUENCE POINTS AND RE-RUN ANOVA WITHOUT THEM #####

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

###################################################