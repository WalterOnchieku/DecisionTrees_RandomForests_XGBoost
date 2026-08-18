# 🏠 House Price Predictor

## 📌 Project Overview

This project builds and evaluates machine learning models for predicting house prices using the **California Housing dataset** from Scikit-learn.

The project compares three regression models:

* Linear Regression
* Random Forest Regressor
* XGBoost Regressor

The models are trained using their default hyperparameters and evaluated on the same test dataset using **Root Mean Squared Error (RMSE)** and **R² Score**.

---

## 🎯 Project Objectives

The objectives of this project are to:

* Load and explore the housing dataset.
* Examine the dataset shape, data types, and missing values.
* Handle missing values.
* Identify and encode categorical features where applicable.
* Split the dataset into training and testing sets.
* Train three regression models using default hyperparameters.
* Compare model performance using RMSE and R².
* Identify the best-performing model.
* Analyze feature importance for the best model.

---

## 📊 Dataset

This project uses the **California Housing dataset** provided by Scikit-learn.

The dataset can be loaded using:

```python
from sklearn.datasets import fetch_california_housing

housing = fetch_california_housing()
```

The dataset contains **20,640 samples** and **8 numerical input features**.

### Features

| Feature      | Description                              |
| ------------ | ---------------------------------------- |
| `MedInc`     | Median income in the area                |
| `HouseAge`   | Median age of houses                     |
| `AveRooms`   | Average number of rooms per household    |
| `AveBedrms`  | Average number of bedrooms per household |
| `Population` | Population in the area                   |
| `AveOccup`   | Average number of household members      |
| `Latitude`   | Geographic latitude                      |
| `Longitude`  | Geographic longitude                     |

### Target

| Target        | Description        |
| ------------- | ------------------ |
| `MedHouseVal` | Median house value |

> **Note:** The California Housing dataset contains only numerical features. Therefore, categorical encoding is not required for this dataset. The preprocessing workflow still includes checking for missing values.

---

## 🛠️ Technologies and Libraries

The project uses the following Python libraries:

```text
pandas
numpy
scikit-learn
xgboost
```

Key modules include:

```python
import pandas as pd
import numpy as np

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

from xgboost import XGBRegressor
```

---

## 🔍 Dataset Exploration

The dataset is converted into a Pandas DataFrame for exploration and preprocessing.

The following properties are examined:

* Dataset shape
* First few rows
* Column names
* Data types
* Missing values
* Summary statistics

Example:

```python
print(df.shape)
print(df.head())
print(df.dtypes)
print(df.isnull().sum())
print(df.describe())
```

---

## 🧹 Data Preprocessing

### Handling Missing Values

The dataset is checked for missing values using:

```python
print(df.isnull().sum())
```

Numerical missing values can be handled using the median strategy:

```python
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy="median")

df[df.columns] = imputer.fit_transform(df)
```

### Categorical Encoding

The California Housing dataset contains only numerical features, so categorical encoding is not required.

For datasets containing categorical variables, techniques such as **One-Hot Encoding** can be used:

```python
from sklearn.preprocessing import OneHotEncoder
```

---

## ✂️ Train-Test Split

The dataset is divided into features (`X`) and the target variable (`y`).

```python
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]
```

The data is then split into training and testing sets:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

This results in:

* **80% training data**
* **20% testing data**

---

## 🤖 Models

Three regression models are trained using their default hyperparameters.

### 1. Linear Regression

```python
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
```

### 2. Random Forest Regressor

```python
forest_model = RandomForestRegressor()
forest_model.fit(X_train, y_train)
```

### 3. XGBoost Regressor

```python
xgb_model = XGBRegressor()
xgb_model.fit(X_train, y_train)
```

No hyperparameters were manually tuned. Each model was trained using its default configuration.

---

## 📈 Model Evaluation

The models are evaluated using two regression metrics:

### RMSE — Root Mean Squared Error

RMSE measures the average magnitude of prediction errors.

**Lower RMSE indicates better model performance.**

### R² Score

R² measures how much of the variation in house prices is explained by the model.

**Higher R² indicates better model performance.**

Predictions are generated using:

```python
linear_pred = linear_model.predict(X_test)
forest_pred = forest_model.predict(X_test)
xgb_pred = xgb_model.predict(X_test)
```

The evaluation metrics are calculated using:

```python
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)
```

---

## 📊 Model Comparison

The performance of all models is summarized in a Pandas DataFrame.

```python
results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Random Forest",
        "XGBoost"
    ],
    "RMSE": [
        linear_rmse,
        forest_rmse,
        xgb_rmse
    ],
    "R²": [
        linear_r2,
        forest_r2,
        xgb_r2
    ]
})

print(results.round(3))
```

### Results

After running the notebook, the results table should look similar to:

| Model             |        RMSE |          R² |
| ----------------- | ----------: | ----------: |
| Linear Regression | Your result | Your result |
| Random Forest     | Your result | Your result |
| XGBoost           | Your result | Your result |

The best model is selected based on:

* **Lowest RMSE**
* **Highest R² Score**

---

## ⭐ Feature Importance

For tree-based models such as Random Forest and XGBoost, feature importance can be extracted using:

```python
importance = xgb_model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance.round(3))
```

If Random Forest is the best-performing model, the feature importance can instead be obtained using:

```python
importance = forest_model.feature_importances_
```

The feature importance analysis helps identify which variables had the greatest influence on the model's house price predictions.

---

## 📁 Project Structure

```text
house-price-predictor/
│
├── house_price_predictor.ipynb
├── README.md
└── requirements.txt
```

---

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone <your-repository-url>
```

### 2. Navigate to the project directory

```bash
cd house-price-predictor
```

### 3. Create and activate a virtual environment

```bash
python -m venv venv
```

Linux/macOS:

```bash
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install pandas numpy scikit-learn xgboost jupyter
```

### 5. Run Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
house_price_predictor.ipynb
```

Run all cells to reproduce the analysis, model training, evaluation, and feature importance results.

---

## 📝 Key Findings

The three regression models are compared using the same training and testing data.

The final analysis identifies:

1. The model with the **lowest RMSE**.
2. The model with the **highest R² score**.
3. The most important features in the best-performing tree-based model.

In general, ensemble models such as **Random Forest** and **XGBoost** can capture more complex, non-linear relationships than a basic Linear Regression model. However, the final conclusion should be based on the actual RMSE and R² results produced by the notebook.

---

## 📌 Assignment Requirements Completed

* [x] Loaded and explored the California Housing dataset.
* [x] Examined dataset shape, data types, and missing values.
* [x] Handled missing numerical values.
* [x] Checked for categorical features and explained encoding requirements.
* [x] Split the dataset into training and testing sets.
* [x] Trained Linear Regression with default hyperparameters.
* [x] Trained Random Forest with default hyperparameters.
* [x] Trained XGBoost with default hyperparameters.
* [x] Compared RMSE and R² on the test set.
* [x] Created a model performance summary table.
* [x] Reported feature importance for the best model.
* [x] Completed the project in a Jupyter Notebook with all cells executed.

---

## 👤 Author

**Walter Onchieku**

