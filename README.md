#Identifying disease stages in claims data: do tabular foundation models outperform ICD-based rules and other machine learning methods?

This repository contains the analysis code for the manuscript submitted to JAMIA Open.
Study overview

This study evaluates the performance of machine learning algorithms, including tabular foundation models, for identifying two chronic hepatitis B disease stages (cirrhosis and inactive carrier status) from French National Health Data System (SNDS) claims data.

The evaluated approaches include:

-    ICD-10-based rule algorithms

-    Elastic Net

-    Random Forest

-    XGBoost

-    K-Nearest Neighbors (KNN)

-    Support Vector Machine (SVM)

-    TabPFN

-    TabICL

Repository structure

The repository is organized into the following directories:

-    R/: R scripts for data preparation, feature selection, model development and evaluation.

-    Python/: Python scripts for tabular foundation model development.

-    figures/: Scripts or resources related to figure generation.

-    supplementary/: Additional analysis scripts.

The repository structure will be updated as the analysis scripts are added.
Data availability

Individual-level SNDS data used in this study cannot be publicly shared because of regulatory and data access restrictions governing French national health claims data and the linked HEPATHER cohort.

The analysis code is publicly available in this repository. It can be used to reproduce the data-processing and modelling workflows with appropriately structured input data.
Software and dependencies

The analyses were conducted using:

-    R version 4.5.1

-    Python version 3.12.10

Additional package requirements and software versions will be documented alongside the corresponding scripts.
Reproducibility

The code is provided to facilitate methodological transparency and reproducibility. Reproducing the study results requires access to appropriately structured input data, which are not included in this repository.
License

See the LICENSE file for details.
