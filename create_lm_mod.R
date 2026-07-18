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