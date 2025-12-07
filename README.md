# IntroMLCapstone
# House Price Prediction – Classic and Literature-Based ML Models

This project implements and compares five machine learning models for predicting house prices using the **"House Prices – Advanced Regression Techniques"** dataset from Kaggle.

The models are:
1. **Linear Regression**
2. **Polynomial Regression (degree = 2)** 
3. **Ridge Regression** 
4. **Random Forest Regressor** 
5. **Support Vector Regression (SVR, RBF kernel)** 

Each model is implemented in its own Jupyter notebook.

## Repository Structure

- `linear_regression.ipynb`  
  baseline linear regression model :
  - Median imputation for numeric features  
  - Most-frequent imputation and one-hot encoding for categorical features  

- `polynomial_regression.ipynb`  
  Implements polynomial regression:
  - Median imputation, scaling, and degree-2 `PolynomialFeatures` for numeric features  
  - One-hot encoding for categorical features

- `ridge_regression.ipynb`  
  Implements Ridge regression with L2 regularization:
  - Same preprocessing as linear regression  
  - Additional `StandardScaler(with_mean=False)` to handle the sparse matrix  
  - Regularization parameter `alpha` (10.0)

- `random_forest.ipynb`  
  Implements a Random Forest Regressor inspired by Li (2023):
  - Same preprocessing pipeline (imputation and one-hot encoding)  
  - `RandomForestRegressor` with several hundred trees  

- `svr.ipynb`  
  Implements an SVR model (RBF kernel) shown in Xu & Nguyen (2022):
  - Imputation and scaling of numeric features, one-hot encoding of categoricals  

- `train.csv`  
  - Kaggle training dataset.  

- Evaluations:
  - Evaluated on RMSE, MAE, and R²
  - Plots: actual vs. predicted, residual scatter, residual histogram

## Dependencies

The code was written in Python and uses the following libraries:

- `python` (3.x)
- `numpy`
- `pandas`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `jupyter` / `jupyterlab` (for running notebooks)
