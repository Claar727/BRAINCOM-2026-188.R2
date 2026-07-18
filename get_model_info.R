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