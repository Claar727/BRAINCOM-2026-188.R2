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