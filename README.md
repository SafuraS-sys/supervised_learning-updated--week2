# Supervised Machine Learning Models (Titanic Dataset)

An end-to-end supervised machine learning project built with Python and Scikit-learn on the Kaggle Titanic dataset (`train.csv`). Building upon Week 1 data cleaning and preprocessing, this repository covers feature engineering, regression cross-validation, and multi-algorithm classification benchmarking.

## Key Highlights
* **Feature Engineering:** Synthesizes `FamilySize` (`SibSp + Parch + 1`), `IsAlone`, and `Fare_Per_Person` (`Fare / FamilySize`) alongside categorical encoding and `StandardScaler` normalization.
* **Regression & Cross-Validation:** Trains a Linear Regression model to predict passenger `Fare` and evaluates generalization via 5-fold cross-validation (`R²`, `MAE`, and `RMSE`) plus standardized feature coefficients.
* **Classification Benchmarking:** Trains and compares four classifiers on `Survived`—**Logistic Regression**, **Decision Tree (`max_depth=5`)**, **Random Forest (`n_estimators=100`)**, and **K-Nearest Neighbors (`k=5`)**—using holdout metrics (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`), confusion matrices, feature importances, and 5-fold cross-validation.

## Repository Contents
* `week2_supervised_learning_v2.py` — End-to-end preprocessing, feature engineering, model training, and evaluation script.
* `Week2_Supervised_Learning_Report_v2.docx` — Technical report documenting methodology, evaluation tables, and model trade-offs.
