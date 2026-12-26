Python analysis code
==============================================

Files
-----
01_full_reanalysis.py (Exploratory / Sensitivity Analysis)
    Broad revision reanalysis used for the manuscript, including nested CV,
    external validation, single-gene/simple-score comparisons, GSE81622
    lupus-nephritis subgroup analysis, Sjogren specificity analysis, and
    supporting tables/figures.

02_final_svm_roc_pipeline.py (Main Manuscript Pipeline)
    Clean final SVM/ROC pipeline for the manuscript's Table 4 and ROC curves.
    This is the main file to cite/use for the revised ML analysis.

requirements.txt
    Main Python dependencies.

Input format for 02_final_svm_roc_pipeline.py
---------------------------------------------
Create an analysis_inputs folder next to the script and add:
  GSE50772.csv
  GSE24706.csv
  GSE49454.csv
  GSE81622.csv
  GSE148601.csv

Each CSV must contain these five columns in this order:
  IFI44L, RSAD2, MX1, ISG15, State
where State = 0 for healthy control and 1 for SLE.

Final ML design
---------------
- Discovery/training cohort: GSE50772 only.
- SLE is the positive class.
- Four fixed features were selected upstream from the bulk transcriptomic/PPI analysis.
- Repeated nested 5x5 cross-validation is used for internal model assessment.
- StandardScaler is fitted inside the CV pipeline.
- Kernel/C/gamma are selected only inside discovery data.
- External cohorts are not used for model tuning.
- External validation: GSE24706, GSE49454, GSE81622, GSE148601.
- External cross-platform scaling is label-free, within-cohort gene-wise z-standardization.
- ROC AUC is based on SVC decision_function; probability estimation and log-loss are not used.
- Table 4 and ROC AUCs are generated from the exact same prediction score vectors.

Important interpretation
------------------------
Because the four genes were selected upstream using the complete GSE50772 discovery cohort,
internal nested-CV results are conditional on this fixed four-gene feature set. Independent
external validation is therefore the principal evidence for cross-cohort generalizability.

-------------------------------------------------------------------------------------------
Authors
-------
- Hafez Hedayati
- Arman Rahimi
- Omid Hamidi
- Saeid Afshar
- Mahdi Taghadosi 