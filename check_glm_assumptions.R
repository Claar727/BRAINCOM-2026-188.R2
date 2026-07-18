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