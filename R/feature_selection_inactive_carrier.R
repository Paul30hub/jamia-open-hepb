library(dplyr)
library(lubridate)
library(tidyr)
library(caret)
library(tictoc)
library(stringr)
library(ranger)

options(max.print = 100000)
options(scipen = 999) # Disable scientific notation


data_statut_hepather <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/data_statut_hepather.rds")

##### SNDS DATA MANAGEMENT: Extract the most relevant variables from each SNDS table
# to predict inactive carrier status in the HEPATHER cohort.

setwd("~/Tables_SNDS_rds")
data_statut_porteur_inactif <- data_statut_hepather %>% filter(!is.na(porteur_inactif))

num_enq_train_sain<- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/num_enq_train_sain.rds")
num_enq_test_sain <- readRDS("C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/num_enq_test_sain.rds")


# Create a feature selection function:

select_variables_permutation <- function(data, outcome, train){
  set.seed(123)

  data_train <- inner_join(data, train) %>% select(-NUM_ENQ)

  X_train <- data_train %>% select(-outcome)

  y_train <- data_train %>% pull(outcome)

  ####### Feature filtering

  # Remove variables with almost exclusively zero values
  X_train <- X_train[, colMeans(X_train == 0, na.rm = TRUE) < 0.99]

  # Correlation filtering
  cor_matrix <- cor(X_train, method = "spearman")

  high_corr <- findCorrelation(
    cor_matrix,
    cutoff = 0.9
  )

  if (length(high_corr) > 0){
    X_train <- X_train[, -high_corr]
  }

  data_train_final <- cbind(y_train, X_train)

  ######## Variable importance estimation using ranger

  rf_model <- ranger(
    formula = y_train ~ .,
    data = data_train_final,
    num.trees = 500,
    importance = "permutation"
  )

  imp <- importance_pvalues(
    rf_model,
    method = "altmann",
    formula = y_train ~ .,
    data = data_train_final,
    num.permutations = 100
  )

  # Select statistically significant variables
  imp <- as.data.frame(imp)
  vars_selected <- rownames(imp)[imp$pvalue <= 0.05]

  return(vars_selected)

}



####################################################
# First, we start with the ER_PRS_F table in the DCIR
####################################################

# DCIR join variables
DCIR_join_vars <- c(
  "FLX_DIS_DTD",
  "FLX_TRT_DTD",
  "FLX_EMT_TYP",
  "FLX_EMT_NUM",
  "FLX_EMT_ORD",
  "ORG_CLE_NUM",
  "DCT_ORD_NUM",
  "PRS_ORD_NUM",
  "REM_TYP_AFF"
)


ER_PRS_F <- readRDS("ER_PRS_F.rds")
ER_ETE_F <- readRDS("ER_ETE_F.rds")

ER_PRS_F_clean <- inner_join(data_statut_porteur_inactif %>% select(NUM_ENQ, porteur_inactif, date_porteur_inactif),
                             ER_PRS_F %>% filter(CPL_MAJ_TOP != "2", !DPN_QLF %in% c("71", "72"), PRS_DPN_QLP != "71") %>% 
                               select(NUM_ENQ, EXE_SOI_DTD, all_of(DCIR_join_vars), PRS_NAT_REF, PRS_PDS_QCP, PSP_SPE_COD, PSP_ACT_NAT)) %>% 
  left_join(ER_ETE_F %>% select(all_of(DCIR_join_vars), ETE_IND_TAA) %>% 
              filter(ETE_IND_TAA != "1" | is.na(ETE_IND_TAA)),by=all_of(DCIR_join_vars)) %>% 
  mutate(EXE_SOI_DTD = dmy(EXE_SOI_DTD))

ER_PRS_F_clean <- ER_PRS_F_clean %>% select(NUM_ENQ, porteur_inactif, date_porteur_inactif, EXE_SOI_DTD, all_of(DCIR_join_vars), PRS_NAT_REF, PRS_PDS_QCP, PSP_SPE_COD, PSP_ACT_NAT) %>% 
  filter(EXE_SOI_DTD >= date_porteur_inactif - years(1) & EXE_SOI_DTD <= date_porteur_inactif + years(1))

# Apply one-hot encoding to obtain a table suitable for machine learning algorithms

vars_a_encoder <- c("PRS_NAT_REF", "PRS_PDS_QCP", "PSP_SPE_COD", "PSP_ACT_NAT")

er_prs_pivot_long <- ER_PRS_F_clean %>% 
  select(NUM_ENQ, porteur_inactif, all_of(vars_a_encoder)) %>% 
  pivot_longer(
    cols = all_of(vars_a_encoder),
    names_to = "variable",
    values_to = "code"
  ) %>% 
  filter(!is.na(code)) %>% 
  count(NUM_ENQ, porteur_inactif, variable, code)


er_prs_encoded <- er_prs_pivot_long %>% 
  unite(var_code, variable, code, sep = ".") %>% 
  pivot_wider(
    names_from = var_code,
    values_from = n,
    values_fill = 0
  )

# The one-hot-encoded table is now available. We assess which variables provide
# information about inactive carrier status.

tic()
res_er_prs <- select_variables_permutation(data = er_prs_encoded, outcome = "porteur_inactif", train = num_enq_train_sain)
toc()

er_prs_final <- er_prs_encoded %>% select(NUM_ENQ, porteur_inactif, all_of(res_er_prs))

saveRDS(er_prs_final, "C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_er_prs_f.rds")


#####################################
# Now process ER_BIO_F
#####################################

ER_BIO_F <- readRDS("ER_BIO_F.rds")

ER_BIO_F_clean <- ER_BIO_F %>% select(all_of(DCIR_join_vars), BIO_PRS_IDE, BIO_ACT_QSN) %>% 
  inner_join(ER_PRS_F_clean %>% select(NUM_ENQ, porteur_inactif, all_of(DCIR_join_vars)),
             by=all_of(DCIR_join_vars)) %>% 
  group_by(NUM_ENQ, porteur_inactif, BIO_PRS_IDE) %>% 
  summarise(qte = sum(as.numeric(BIO_ACT_QSN), na.rm = T),
            .groups = "drop")

# Apply one-hot encoding to obtain a table suitable for machine learning algorithms

er_bio_encoded <- ER_BIO_F_clean %>% 
  pivot_wider(
    names_from = BIO_PRS_IDE,
    values_from = qte,
    values_fill = 0,
    names_prefix = "BIO_PRS_IDE."
  )

# Feature selection

tic()
res_er_bio <- select_variables_permutation(data = er_bio_encoded, outcome = "porteur_inactif", train = num_enq_train_sain)
toc()

er_bio_final <- er_bio_encoded %>% select(NUM_ENQ, porteur_inactif, all_of(res_er_bio))

saveRDS(er_bio_final, "C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_er_bio_f.rds")



#####################################
# Now process ER_CAM_F
#####################################

ER_CAM_F <- readRDS("ER_CAM_F.rds")

ER_CAM_F_clean <- ER_CAM_F %>% select(all_of(DCIR_join_vars), CAM_PRS_IDE) %>% 
  inner_join(ER_PRS_F_clean %>% select(NUM_ENQ, porteur_inactif, all_of(DCIR_join_vars)),
             by=all_of(DCIR_join_vars)) %>% 
  group_by(NUM_ENQ, porteur_inactif, CAM_PRS_IDE) %>% 
  summarise(qte = n(),
            .groups = "drop")

# Apply one-hot encoding to obtain a table suitable for machine learning algorithms

er_cam_encoded <- ER_CAM_F_clean %>% 
  pivot_wider(
    names_from = CAM_PRS_IDE,
    values_from = qte,
    values_fill = 0,
    names_prefix = "CAM_PRS_IDE."
  )

# Feature selection

tic()
res_er_cam <- select_variables_permutation(data = er_cam_encoded, outcome = "porteur_inactif", train = num_enq_train_sain)
toc()

er_cam_final <- er_cam_encoded %>% select(NUM_ENQ, porteur_inactif, all_of(res_er_cam))

saveRDS(er_cam_final, "C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_er_cam_f.rds")



#####################################
# Now process ER_PHA_F
#####################################

ER_PHA_F <- readRDS("ER_PHA_F.rds")
IR_PHA_R <- read.csv("IR_PHA_R_0000.csv", sep = ";") %>% 
  filter(PHA_CIP_C13 != 9999999999999) %>% 
  mutate(PHA_CIP_C13 = as.character(PHA_CIP_C13),
         PHA_CIP_UCD = as.character(PHA_CIP_UCD))

ER_PHA_F_clean <- ER_PHA_F %>% select(all_of(DCIR_join_vars), PHA_PRS_C13, PHA_ACT_QSN) %>% 
  inner_join(ER_PRS_F_clean %>% select(NUM_ENQ, porteur_inactif, all_of(DCIR_join_vars)),
             by=all_of(DCIR_join_vars)) %>% 
  left_join(IR_PHA_R %>% select(PHA_CIP_C13, PHA_ATC_CLA), by=c("PHA_PRS_C13"="PHA_CIP_C13")) %>% 
  group_by(NUM_ENQ, porteur_inactif, PHA_ATC_CLA) %>% 
  summarise(qte = sum(as.numeric(PHA_ACT_QSN), na.rm = T),
            .groups = "drop")

# Apply one-hot encoding to obtain a table suitable for machine learning algorithms

er_pha_encoded <- ER_PHA_F_clean %>% 
  pivot_wider(
    names_from = PHA_ATC_CLA,
    values_from = qte,
    values_fill = 0,
    names_prefix = "PHA_ATC_CLA."
  )

# Feature selection

tic()
res_er_pha <- select_variables_permutation(data = er_pha_encoded, outcome = "porteur_inactif", train = num_enq_train_sain)
toc()

er_pha_final <- er_pha_encoded %>% select(NUM_ENQ, porteur_inactif, all_of(res_er_pha))

saveRDS(er_pha_final, "C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_er_pha_f.rds")


#####################################
# Now process ER_UCD_F
#####################################

ER_UCD_F <- readRDS("ER_UCD_F.rds")

ER_UCD_F_clean <- ER_UCD_F %>% select(all_of(DCIR_join_vars), UCD_UCD_COD, UCD_DLV_NBR) %>% 
  inner_join(ER_PRS_F_clean %>% select(NUM_ENQ, porteur_inactif, all_of(DCIR_join_vars)),
             by=all_of(DCIR_join_vars)) %>%
  group_by(NUM_ENQ, porteur_inactif, UCD_UCD_COD) %>% 
  summarise(qte = sum(as.numeric(UCD_DLV_NBR), na.rm = T),
            .groups = "drop")

# Apply one-hot encoding to obtain a table suitable for machine learning algorithms

er_ucd_encoded <- ER_UCD_F_clean %>% 
  pivot_wider(
    names_from = UCD_UCD_COD,
    values_from = qte,
    values_fill = 0,
    names_prefix = "UCD_COD."
  )

# Feature selection

tic()
res_er_ucd <- select_variables_permutation(data = er_ucd_encoded, outcome = "porteur_inactif", train = num_enq_train_sain)
toc()

er_ucd_final <- er_ucd_encoded %>% select(NUM_ENQ, porteur_inactif, all_of(res_er_ucd))

saveRDS(er_ucd_final, "C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_er_ucd_f.rds")



#####################################
# Now process ER_ARO_F
#####################################

ER_ARO_F <- readRDS("ER_ARO_F.rds")

ER_ARO_F_clean <- ER_ARO_F %>% select(all_of(DCIR_join_vars), ARO_PRS_NAT) %>% 
  inner_join(ER_PRS_F_clean %>% select(NUM_ENQ, porteur_inactif, all_of(DCIR_join_vars)),
             by=all_of(DCIR_join_vars)) %>% 
  group_by(NUM_ENQ, porteur_inactif, ARO_PRS_NAT) %>% 
  summarise(qte = n(),
            .groups = "drop")

# Apply one-hot encoding to obtain a table suitable for machine learning algorithms

er_aro_encoded <- ER_ARO_F_clean %>% 
  pivot_wider(
    names_from = ARO_PRS_NAT,
    values_from = qte,
    values_fill = 0,
    names_prefix = "ARO_PRS_NAT."
  )

# Feature selection

tic()
res_er_aro <- select_variables_permutation(data = er_aro_encoded, outcome = "porteur_inactif", train = num_enq_train_sain)
toc()

er_aro_final <- er_aro_encoded %>% select(NUM_ENQ, porteur_inactif, all_of(res_er_aro))

saveRDS(er_aro_final, "C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_er_aro_f.rds")



#####################################
# Now process ER_TIP_F
#####################################

ER_TIP_F <- readRDS("ER_TIP_F.rds")

ER_TIP_F_clean <- ER_TIP_F %>% select(all_of(DCIR_join_vars), TIP_PRS_IDE, TIP_ACT_QSN) %>% 
  inner_join(ER_PRS_F_clean %>% select(NUM_ENQ, porteur_inactif, all_of(DCIR_join_vars)),
             by=all_of(DCIR_join_vars)) %>% 
  group_by(NUM_ENQ, porteur_inactif, TIP_PRS_IDE) %>% 
  summarise(qte = sum(as.numeric(TIP_ACT_QSN), na.rm = T),
            .groups = "drop")

# Apply one-hot encoding to obtain a table suitable for machine learning algorithms

er_tip_encoded <- ER_TIP_F_clean %>% 
  pivot_wider(
    names_from = TIP_PRS_IDE,
    values_from = qte,
    values_fill = 0,
    names_prefix = "TIP_PRS_IDE."
  )

# Feature selection

tic()
res_er_tip <- select_variables_permutation(data = er_tip_encoded, outcome = "porteur_inactif", train = num_enq_train_sain)
toc()

er_tip_final <- er_tip_encoded %>% select(NUM_ENQ, porteur_inactif, all_of(res_er_tip))

saveRDS(er_tip_final, "C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_er_tip_f.rds")


#########################################################
# Now process the MCO database, starting with MCO_C and MCO_B
#########################################################

# MCO join variables

MCO_join_vars <- c("ETA_NUM", "RSA_NUM")

# Healthcare facilities to exclude
eta_num_supr <- c("130780521","130783236","130783293","130784234","130804297","600100101","750041543","750100018",
                  "750100042","750100075","750100083","750100091","750100109","750100125","750100166","750100208",
                  "750100216","750100232","750100273","750100299","750801441","750803447","750803454","910100015",
                  "910100023","920100013","920100021","920100039","920100047","920100054","920100062","930100011",
                  "930100037","930100045","940100027","940100035","940100043","940100050","940100068","950100016",
                  "690783154","690784137","690784152","690784178","690787478","830100558")


T_MCO_C <- readRDS("T_MCO_C.rds")
T_MCO_B <- readRDS("T_MCO_B.rds")

T_MCO_C_clean <- inner_join(data_statut_porteur_inactif %>% select(NUM_ENQ, porteur_inactif, date_porteur_inactif),
                            T_MCO_C %>% filter(NIR_RET=="0",NAI_RET=="0",SEX_RET=="0",SEJ_RET=="0",FHO_RET=="0",PMS_RET=="0",DAT_RET=="0") %>%
                              filter(!ETA_NUM %in% all_of(eta_num_supr)) %>% 
                              select(NUM_ENQ,EXE_SOI_DTD,all_of(MCO_join_vars)))

T_MCO_C_clean <- T_MCO_C_clean %>% filter(EXE_SOI_DTD >= date_porteur_inactif - years(1) & EXE_SOI_DTD <= date_porteur_inactif + years(1))

T_MCO_B_clean <- inner_join(T_MCO_C_clean %>% select(NUM_ENQ, porteur_inactif, all_of(MCO_join_vars)),
                            T_MCO_B %>% filter(substr(GRG_GHM,1,2)!="90",is.na(SEJ_TYP)|SEJ_TYP!="B") %>%
                              select(all_of(MCO_join_vars), GRG_GHM), by=all_of(MCO_join_vars))

# Apply one-hot encoding to obtain a table suitable for machine learning algorithms

t_mco_b_long <- T_MCO_B_clean %>% 
  group_by(NUM_ENQ, porteur_inactif, GRG_GHM) %>% 
  summarise(qte = n(),
            .groups = "drop")

t_mco_b_encoded <- t_mco_b_long %>% 
  pivot_wider(
    names_from = GRG_GHM,
    values_from = qte,
    values_fill = 0,
    names_prefix = "GRG_GHM."
  )

# Feature selection

tic()
res_mco_b <- select_variables_permutation(data = t_mco_b_encoded, outcome = "porteur_inactif", train = num_enq_train_sain)
toc()

mco_b_final <- t_mco_b_encoded %>% select(NUM_ENQ, porteur_inactif, all_of(res_mco_b))

saveRDS(mco_b_final, "C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_t_mco_b.rds")


#####################################
# Now process T_MCO_UM
#####################################

T_MCO_UM <- readRDS("T_MCO_UM.rds")

T_MCO_UM_clean <- T_MCO_UM %>% select(all_of(MCO_join_vars), DGN_PAL, DGN_REL) %>% 
  inner_join(T_MCO_B_clean %>% select(NUM_ENQ, porteur_inactif, all_of(MCO_join_vars)),
             by=all_of(MCO_join_vars)) %>% 
  mutate(DGN_REL = str_remove(DGN_REL, "\\+.*")) %>% 
  mutate(DGN_PAL = str_remove(DGN_PAL, "\\+.*"))

vars_a_encoder <- c("DGN_PAL", "DGN_REL")

t_mco_um_long <- T_MCO_UM_clean %>% 
  select(NUM_ENQ, porteur_inactif, all_of(vars_a_encoder)) %>% 
  pivot_longer(
    cols = all_of(vars_a_encoder),
    names_to = "variable",
    values_to = "code"
  ) %>% 
  filter(!is.na(code), !code=="") %>% 
  count(NUM_ENQ, porteur_inactif, variable, code)


t_mco_um_encoded <- t_mco_um_long %>% 
  unite(var_code, variable, code, sep = ".") %>% 
  pivot_wider(
    names_from = var_code,
    values_from = n,
    values_fill = 0
  )

# Feature selection

tic()
res_mco_um <- select_variables_permutation(data = t_mco_um_encoded, outcome = "porteur_inactif", train = num_enq_train_sain)
toc()

mco_um_final <- t_mco_um_encoded %>% select(NUM_ENQ, porteur_inactif, all_of(res_mco_um))

saveRDS(mco_um_final, "C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_t_mco_um.rds")



#####################################
# Now process T_MCO_FL
#####################################

T_MCO_FL <- readRDS("T_MCO_FL.rds")

T_MCO_FL_clean <- T_MCO_FL %>% select(all_of(MCO_join_vars), NABM_COD, ACT_NBR) %>% 
  inner_join(T_MCO_B_clean %>% select(NUM_ENQ, porteur_inactif, all_of(MCO_join_vars)),
             by=all_of(MCO_join_vars)) %>% 
  group_by(NUM_ENQ, porteur_inactif, NABM_COD) %>% 
  summarise(qte = sum(as.numeric(ACT_NBR), na.rm = T),
            .groups = "drop")

# Apply one-hot encoding to obtain a table suitable for machine learning algorithms

t_mco_fl_encoded <- T_MCO_FL_clean %>% 
  pivot_wider(
    names_from = NABM_COD,
    values_from = qte,
    values_fill = 0,
    names_prefix = "NABM_COD."
  )

# Feature selection

tic()
res_mco_fl <- select_variables_permutation(data = t_mco_fl_encoded, outcome = "porteur_inactif", train = num_enq_train_sain)
toc()

mco_fl_final <- t_mco_fl_encoded %>% select(NUM_ENQ, porteur_inactif, all_of(res_mco_fl))

saveRDS(mco_fl_final, "C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_t_mco_fl.rds")



#####################################
# Now process T_MCO_FH
#####################################

T_MCO_FH <- readRDS("T_MCO_FH.rds")

T_MCO_FH_clean <- T_MCO_FH %>% select(all_of(MCO_join_vars), UCD_UCD_COD, QUA_COD) %>% 
  inner_join(T_MCO_B_clean %>% select(NUM_ENQ, porteur_inactif, all_of(MCO_join_vars)),
             by=all_of(MCO_join_vars)) %>% 
  group_by(NUM_ENQ, porteur_inactif, UCD_UCD_COD) %>% 
  summarise(qte = sum(as.numeric(QUA_COD), na.rm = T),
            .groups = "drop")

# Insufficient information in this table



#####################################
# Now process T_MCO_FM
#####################################

T_MCO_FM <- readRDS("T_MCO_FM.rds")

T_MCO_FM_clean <- T_MCO_FM %>% select(all_of(MCO_join_vars), CCAM_COD) %>% 
  inner_join(T_MCO_B_clean %>% select(NUM_ENQ, porteur_inactif, all_of(MCO_join_vars)),
             by=all_of(MCO_join_vars)) %>% 
  group_by(NUM_ENQ, porteur_inactif, CCAM_COD) %>% 
  summarise(qte = n(),
            .groups = "drop")

# Apply one-hot encoding to obtain a table suitable for machine learning algorithms

t_mco_fm_encoded <- T_MCO_FM_clean %>% 
  pivot_wider(
    names_from = CCAM_COD,
    values_from = qte,
    values_fill = 0,
    names_prefix = "CCAM_COD."
  )


# Feature selection

tic()
res_mco_fm <- select_variables_permutation(data = t_mco_fm_encoded, outcome = "porteur_inactif", train = num_enq_train_sain)
toc()

mco_fm_final <- t_mco_fm_encoded %>% select(NUM_ENQ, porteur_inactif, all_of(res_mco_fm))

saveRDS(mco_fm_final, "C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_t_mco_fm.rds")




#####################################
# Now process T_MCO_A
#####################################

T_MCO_A <- readRDS("T_MCO_A.rds")

T_MCO_A_clean <- T_MCO_A %>% select(all_of(MCO_join_vars), CDC_ACT) %>% 
  inner_join(T_MCO_B_clean %>% select(NUM_ENQ, porteur_inactif, all_of(MCO_join_vars)),
             by=all_of(MCO_join_vars)) %>% 
  group_by(NUM_ENQ, porteur_inactif, CDC_ACT) %>% 
  summarise(qte = n(),
            .groups = "drop")

# Apply one-hot encoding to obtain a table suitable for machine learning algorithms

t_mco_a_encoded <- T_MCO_A_clean %>% 
  pivot_wider(
    names_from = CDC_ACT,
    values_from = qte,
    values_fill = 0,
    names_prefix = "CDC_ACT."
  )


# Feature selection

tic()
res_mco_a <- select_variables_permutation(data = t_mco_a_encoded, outcome = "porteur_inactif", train = num_enq_train_sain)
toc()

mco_a_final <- t_mco_a_encoded %>% select(NUM_ENQ, porteur_inactif, all_of(res_mco_a))

saveRDS(mco_a_final, "C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_t_mco_a.rds")




#####################################
# Now process T_MCO_D
#####################################

T_MCO_D <- readRDS("T_MCO_D.rds")

T_MCO_D_clean <- T_MCO_D %>% select(all_of(MCO_join_vars), ASS_DGN) %>% 
  inner_join(T_MCO_B_clean %>% select(NUM_ENQ, porteur_inactif, all_of(MCO_join_vars)),
             by=all_of(MCO_join_vars)) %>% mutate(ASS_DGN = str_remove(ASS_DGN, "\\+.*")) %>% 
  group_by(NUM_ENQ, porteur_inactif, ASS_DGN) %>% 
  summarise(qte = n(),
            .groups = "drop")

# Apply one-hot encoding to obtain a table suitable for machine learning algorithms

t_mco_d_encoded <- T_MCO_D_clean %>% 
  pivot_wider(
    names_from = ASS_DGN,
    values_from = qte,
    values_fill = 0,
    names_prefix = "ASS_DGN."
  )


# Feature selection

tic()
res_mco_d <- select_variables_permutation(data = t_mco_d_encoded, outcome = "porteur_inactif", train = num_enq_train_sain)
toc()

mco_d_final <- t_mco_d_encoded %>% select(NUM_ENQ, porteur_inactif, all_of(res_mco_d))

saveRDS(mco_d_final, "C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_t_mco_d.rds")



#########################################################
# Now process outpatient procedures in the MCO database,
# starting with MCO_CSTC and MCO_FASTC
#########################################################

# PMSI/MCOCSTC join variables
MCOCSTC_join_vars <- c(
  "ETA_NUM",
  "SEQ_NUM"
) 


T_MCO_CSTC <- readRDS("T_MCO_CSTC.rds")
T_MCO_FASTC <- readRDS("T_MCO_FASTC.rds")

T_MCO_CSTC_clean <- inner_join(data_statut_porteur_inactif %>% select(NUM_ENQ, porteur_inactif, date_porteur_inactif),
                               T_MCO_CSTC %>% filter(NIR_RET=="0",NAI_RET=="0",SEX_RET=="0", IAS_RET=="0", ENT_DAT_RET=="0") %>%
                                 filter(!ETA_NUM %in% all_of(eta_num_supr)) %>% 
                                 mutate(EXE_SOI_DTD = dmy(EXE_SOI_DTD)) %>% 
                                 select(NUM_ENQ,EXE_SOI_DTD,all_of(MCOCSTC_join_vars)))

T_MCO_CSTC_clean <- T_MCO_CSTC_clean %>% filter(EXE_SOI_DTD >= date_porteur_inactif - years(1) & EXE_SOI_DTD <= date_porteur_inactif + years(1))

T_MCO_FASTC_clean <- inner_join(T_MCO_CSTC_clean %>% select(NUM_ENQ, porteur_inactif, all_of(MCOCSTC_join_vars)),
                                T_MCO_FASTC %>% select(all_of(MCOCSTC_join_vars)), by=all_of(MCOCSTC_join_vars))

#######################################
# Now process T_MCO_FHSTC
#######################################

T_MCO_FHSTC <- readRDS("T_MCO_FHSTC.rds")

T_MCO_FHSTC_clean <- T_MCO_FHSTC %>% select(all_of(MCOCSTC_join_vars), UCD_UCD_COD, QUA) %>% 
  inner_join(T_MCO_FASTC_clean %>% select(NUM_ENQ, porteur_inactif, all_of(MCOCSTC_join_vars)),
             by=all_of(MCOCSTC_join_vars)) %>% 
  group_by(NUM_ENQ, porteur_inactif, UCD_UCD_COD) %>% 
  summarise(qte = sum(as.numeric(QUA), na.rm = T),
            .groups = "drop")

# Insufficient information in this table.



#######################################
# Now process T_MCO_FLSTC
#######################################

T_MCO_FLSTC <- readRDS("T_MCO_FLSTC.rds")

T_MCO_FLSTC_clean <- T_MCO_FLSTC %>% select(all_of(MCOCSTC_join_vars), NABM_COD, ACT_NBR) %>% 
  inner_join(T_MCO_FASTC_clean %>% select(NUM_ENQ, porteur_inactif, all_of(MCOCSTC_join_vars)),
             by=all_of(MCOCSTC_join_vars)) %>% 
  group_by(NUM_ENQ, porteur_inactif, NABM_COD) %>% 
  summarise(qte = sum(as.numeric(ACT_NBR), na.rm = T),
            .groups = "drop")


# Apply one-hot encoding to obtain a table suitable for machine learning algorithms

t_mco_flstc_encoded <- T_MCO_FLSTC_clean %>% 
  pivot_wider(
    names_from = NABM_COD,
    values_from = qte,
    values_fill = 0,
    names_prefix = "NABM_COD."
  )


# Feature selection

tic()
res_mco_flstc <- select_variables_permutation(data = t_mco_flstc_encoded, outcome = "porteur_inactif", train = num_enq_train_sain)
toc()

mco_flstc_final <- t_mco_flstc_encoded %>% select(NUM_ENQ, porteur_inactif, all_of(res_mco_flstc))

saveRDS(mco_flstc_final, "C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_t_mco_flstc.rds")



#######################################
# Now process T_MCO_FMSTC
#######################################

T_MCO_FMSTC <- readRDS("T_MCO_FMSTC.rds")

T_MCO_FMSTC_clean <- T_MCO_FMSTC %>% select(all_of(MCOCSTC_join_vars), CCAM_COD) %>% 
  inner_join(T_MCO_FASTC_clean %>% select(NUM_ENQ, porteur_inactif, all_of(MCOCSTC_join_vars)),
             by=all_of(MCOCSTC_join_vars)) %>% 
  group_by(NUM_ENQ, porteur_inactif, CCAM_COD) %>% 
  summarise(qte = n(),
            .groups = "drop")


# Apply one-hot encoding to obtain a table suitable for machine learning algorithms

t_mco_fmstc_encoded <- T_MCO_FMSTC_clean %>% 
  pivot_wider(
    names_from = CCAM_COD,
    values_from = qte,
    values_fill = 0,
    names_prefix = "CCAM_COD."
  )


# Feature selection

tic()
res_mco_fmstc <- select_variables_permutation(data = t_mco_fmstc_encoded, outcome = "porteur_inactif", train = num_enq_train_sain)
toc()

mco_fmstc_final <- t_mco_fmstc_encoded %>% select(NUM_ENQ, porteur_inactif, all_of(res_mco_fmstc))

saveRDS(mco_fmstc_final, "C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/feature_selection_porteur_inactif/vars_t_mco_fmstc.rds")
