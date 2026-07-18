source("get_model_info.R")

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