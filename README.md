# California House Price Prediction

A Machine Learning project that predicts median house values in California using Linear Regression and Regularized Regression models (Ridge and Lasso).

## Project Overview

This project implements an end-to-end supervised machine learning workflow using Python and Scikit-learn.

The objective is to predict house prices based on geographical, demographic and housing-related features.

## Tech Stack

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## Dataset

**California Housing Dataset**

Source: [Kaggle – California Housing Prices](https://www.kaggle.com/datasets/camnugent/california-housing-prices)

- Total records: 20,640
- Total features: 9 input features
- Target variable: `median_house_value`
- Numerical features: 8
- Categorical features: 1

### Input Features

- longitude
- latitude
- housing_median_age
- total_rooms
- total_bedrooms
- population
- households
- median_income
- ocean_proximity

**Target:** `median_house_value`

## Project Workflow

1. Dataset loading and exploration
2. Exploratory Data Analysis (EDA)
3. Missing value handling using SimpleImputer
4. Categorical encoding using OneHotEncoder
5. Feature scaling using StandardScaler
6. Train-test splitting (80:20)
7. Model training
8. Model evaluation
9. Residual analysis
10. Regularization using Ridge and Lasso
11. Cross-validation
12. Hyperparameter tuning using GridSearchCV

## Models Implemented

### 1. Linear Regression
Used as the baseline regression model to predict continuous house prices.

### 2. Ridge Regression
Applied L2 regularization to control coefficient magnitude.

### 3. Lasso Regression
Applied L1 regularization to penalize coefficients and potentially perform feature selection.

## Model Evaluation

Models were evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score
- 5-Fold Cross-Validation

### Final Model Performance

**Selected Model: Ridge Regression**

| Metric | Result |
|---|---:|
| MAE | 50,676.92 |
| RMSE | 70,066.02 |
| R² Score | 0.6254 |
| Best Alpha | 1.0 |

### Model Comparison

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 50,670.49 | 70,059.19 | 0.625 |
| Ridge Regression | 50,676.92 | 70,066.02 | 0.625 |
| Lasso Regression | 50,669.89 | 70,082.94 | 0.625 |

Ridge Regression was selected based on its marginally highest mean cross-validation R² score of 0.6476.

The performance difference between the three models was negligible.

## Cross-Validation

5-Fold Cross-Validation was used to evaluate model stability.

| Model | Mean CV R² | Standard Deviation |
|---|---:|---:|
| Linear Regression | 0.6475 | 0.0115 |
| Ridge Regression | 0.6476 | 0.0114 |
| Lasso Regression | 0.6473 | 0.0110 |

GridSearchCV was used to tune
