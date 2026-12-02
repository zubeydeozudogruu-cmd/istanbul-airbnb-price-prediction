# Istanbul Airbnb Price Prediction

A Computer Engineering data science final project exploring Istanbul Airbnb listing prices through statistical analysis and machine learning.

## Project overview

The goal is to investigate associations between listing characteristics and prices, and compare regression models for price prediction.

## Dataset

- 23,728 original listings and 16 columns
- 23,725 listings after excluding three zero-price records
- 39 districts and four room types
- Target: `price`

The original dataset is not redistributed because its source, collection date, currency and redistribution license have not been verified.

## Methodology

1. Descriptive statistics, missing values, duplicates and logical consistency checks.
2. IQR-based outlier detection; potential outliers retained.
3. Exploratory visualization, logarithmic transformation, Pearson and Spearman correlations.
4. Shapiro-Wilk, Levene, Kruskal-Wallis and Mann-Whitney U tests, with Holm correction and effect sizes.
5. One-hot encoding, imputation and scaling within a preprocessing pipeline.
6. Host-grouped train/test split and three-fold GroupKFold cross-validation.
7. Regression model comparison using MAE, RMSE and R².

## Models

- Median Dummy Regressor (baseline)
- Linear Regression
- Ridge Regression
- Decision Tree
- Random Forest
- Histogram Gradient Boosting
- Histogram Gradient Boosting with log-transformed target

## Results

The log-target Histogram Gradient Boosting model was selected using training cross-validation MAE.

| Held-out test metric | Value |
|---|---:|
| MAE | 252.05 |
| RMSE | 1018.46 |
| R² | 0.0258 |
| MAE improvement over median baseline | 12.22% |

Predictive power remains limited despite improvement over the baseline. Extreme prices and missing property characteristics are possible contributors, not experimentally established causes.

## Getting started

```bash
pip install -r requirements.txt
jupyter notebook
```

Obtain the original dataset separately and place `listings.csv` alongside `Airbnb_Final_Projesi.ipynb`. Open the notebook and run all cells. Saved outputs have been cleared for public sharing.

## Limitations and future work

- Currency and collection date remain unverified.
- Listing prices are not necessarily actual booking prices.
- Property size, capacity and detailed amenities are unavailable.
- Repeated hosts may violate independence assumptions in hypothesis tests.
- Exploratory analysis used the full dataset; evaluation is not fully blind external validation.
- Future work: richer features, grouped hyperparameter tuning and external validation.

## Technologies

Python, Jupyter, Pandas, NumPy, Matplotlib, Seaborn, SciPy, Statsmodels and Scikit-learn.
