# ============================================================
# WEEK 4: PREDICTIVE MODELING AND OPTIMIZATION IN LOGISTICS
# Delivery Time Prediction using Machine Learning
# ============================================================

# -----------------------------
# 1. Import Libraries
# -----------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# -----------------------------
# 2. Load Dataset
# -----------------------------

df = pd.read_csv("Week3_Logistics_Simulated_Dataset.csv")

print("=" * 60)
print("LOGISTICS DATASET")
print("=" * 60)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
print(df.info())

print("\nDescriptive Statistics:")
print(df.describe())


# -----------------------------
# 3. Check Missing Values
# -----------------------------

print("\n" + "=" * 60)
print("MISSING VALUE CHECK")
print("=" * 60)

print(df.isnull().sum())


# -----------------------------
# 4. Select Features and Target
# -----------------------------

# Features used for prediction
features = [
    "Distance_KM",
    "Shipment_Volume",
    "Transportation_Cost"
]

X = df[features]

# Target variable
y = df["Delivery_Days"]

print("\nSelected Features:")
print(features)

print("\nTarget Variable:")
print("Delivery_Days")


# -----------------------------
# 5. Train-Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n" + "=" * 60)
print("TRAIN TEST SPLIT")
print("=" * 60)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))


# ============================================================
# MODEL 1 - LINEAR REGRESSION
# ============================================================

print("\n" + "=" * 60)
print("LINEAR REGRESSION")
print("=" * 60)


# Create model
linear_model = LinearRegression()

# Train model
linear_model.fit(X_train, y_train)

# Prediction
linear_pred = linear_model.predict(X_test)


# -----------------------------
# Linear Regression Evaluation
# -----------------------------

linear_mae = mean_absolute_error(
    y_test,
    linear_pred
)

linear_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        linear_pred
    )
)

linear_r2 = r2_score(
    y_test,
    linear_pred
)

print("\nLinear Regression Results")

print("MAE:",
      round(linear_mae, 3))

print("RMSE:",
      round(linear_rmse, 3))

print("R2 Score:",
      round(linear_r2, 3))


# ============================================================
# MODEL 2 - RANDOM FOREST
# ============================================================

print("\n" + "=" * 60)
print("RANDOM FOREST REGRESSION")
print("=" * 60)


# Create Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

# Train model
rf_model.fit(X_train, y_train)

# Prediction
rf_pred = rf_model.predict(X_test)


# -----------------------------
# Random Forest Evaluation
# -----------------------------

rf_mae = mean_absolute_error(
    y_test,
    rf_pred
)

rf_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        rf_pred
    )
)

rf_r2 = r2_score(
    y_test,
    rf_pred
)

print("\nRandom Forest Results")

print("MAE:",
      round(rf_mae, 3))

print("RMSE:",
      round(rf_rmse, 3))

print("R2 Score:",
      round(rf_r2, 3))


# ============================================================
# MODEL COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)


comparison = pd.DataFrame({

    "Model": [
        "Linear Regression",
        "Random Forest"
    ],

    "MAE": [
        linear_mae,
        rf_mae
    ],

    "RMSE": [
        linear_rmse,
        rf_rmse
    ],

    "R2": [
        linear_r2,
        rf_r2
    ]

})

print(comparison)


# -----------------------------
# Select Best Model
# -----------------------------

if rf_mae < linear_mae:

    best_model = "Random Forest"

else:

    best_model = "Linear Regression"


print("\nBest Model:",
      best_model)


# ============================================================
# 5-FOLD CROSS VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("5-FOLD CROSS VALIDATION")
print("=" * 60)


cv_scores = cross_val_score(
    rf_model,
    X,
    y,
    cv=5,
    scoring="neg_mean_absolute_error"
)

cv_mae = -cv_scores.mean()

print("Cross Validation MAE:",
      round(cv_mae, 3))

print("\nIndividual Fold Scores:")

for i, score in enumerate(
        -cv_scores,
        start=1):

    print(
        "Fold",
        i,
        ":",
        round(score, 3)
    )


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 60)
print("FEATURE IMPORTANCE")
print("=" * 60)


feature_importance = pd.Series(

    rf_model.feature_importances_,

    index=features

).sort_values(
    ascending=False
)

print(feature_importance)


# Find most important feature
most_important_feature = (
    feature_importance.index[0]
)

print(
    "\nMost Important Feature:",
    most_important_feature
)


# ============================================================
# VISUALIZATION 1
# ACTUAL VS PREDICTED
# ============================================================

plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    rf_pred,
    alpha=0.7
)

# Reference line
minimum = min(
    y_test.min(),
    rf_pred.min()
)

maximum = max(
    y_test.max(),
    rf_pred.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel(
    "Actual Delivery Days"
)

plt.ylabel(
    "Predicted Delivery Days"
)

plt.title(
    "Actual vs Predicted Delivery Time"
)

plt.tight_layout()

plt.show()


# ============================================================
# VISUALIZATION 2
# MODEL COMPARISON
# ============================================================

plt.figure(figsize=(8, 5))

models = [
    "Linear Regression",
    "Random Forest"
]

mae_values = [
    linear_mae,
    rf_mae
]

plt.bar(
    models,
    mae_values
)

plt.xlabel(
    "Model"
)

plt.ylabel(
    "Mean Absolute Error"
)

plt.title(
    "Model Performance Comparison"
)

plt.tight_layout()

plt.show()


# ============================================================
# VISUALIZATION 3
# FEATURE IMPORTANCE
# ============================================================

plt.figure(figsize=(8, 5))

feature_importance.sort_values().plot(
    kind="barh"
)

plt.xlabel(
    "Importance"
)

plt.ylabel(
    "Feature"
)

plt.title(
    "Random Forest Feature Importance"
)

plt.tight_layout()

plt.show()


# ============================================================
# VISUALIZATION 4
# PREDICTION ERROR / RESIDUAL
# ============================================================

residuals = (
    y_test.values - rf_pred
)

plt.figure(figsize=(8, 5))

plt.scatter(
    rf_pred,
    residuals,
    alpha=0.7
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel(
    "Predicted Delivery Days"
)

plt.ylabel(
    "Prediction Error"
)

plt.title(
    "Random Forest Residual Analysis"
)

plt.tight_layout()

plt.show()


# ============================================================
# NEW SHIPMENT PREDICTION
# ============================================================

print("\n" + "=" * 60)
print("NEW SHIPMENT PREDICTION")
print("=" * 60)


# Example new shipment
new_shipment = pd.DataFrame({

    "Distance_KM": [450],

    "Shipment_Volume": [100],

    "Transportation_Cost": [2300]

})


print("\nNew Shipment:")
print(new_shipment)


# Predict delivery days
new_prediction = rf_model.predict(
    new_shipment
)

print(
    "\nPredicted Delivery Days:",
    round(
        new_prediction[0],
        2
    )
)


# ============================================================
# BUSINESS INSIGHTS
# ============================================================

print("\n" + "=" * 60)
print("BUSINESS INSIGHTS")
print("=" * 60)


print(
    "\n1. The machine learning model can estimate "
    "delivery time before shipment dispatch."
)

print(
    "\n2. Feature importance identifies the operational "
    "variables that influence delivery time."
)

print(
    "\n3. Long-distance shipments can be monitored "
    "more carefully for possible delays."
)

print(
    "\n4. High-risk shipments can receive additional "
    "resources such as vehicles or drivers."
)

print(
    "\n5. Prediction results can support route planning "
    "and logistics resource allocation."
)


# ============================================================
# OPTIMIZATION RECOMMENDATIONS
# ============================================================

print("\n" + "=" * 60)
print("OPTIMIZATION RECOMMENDATIONS")
print("=" * 60)


print(
    "\n1. Route Optimization:"
    "\n   Reduce unnecessary travel distance."
)

print(
    "\n2. Early Delay Detection:"
    "\n   Flag shipments with high predicted delivery time."
)

print(
    "\n3. Resource Allocation:"
    "\n   Allocate additional vehicles and drivers "
    "to high-risk shipments."
)

print(
    "\n4. Shipment Planning:"
    "\n   Plan vehicle capacity based on shipment volume."
)

print(
    "\n5. Cost Optimization:"
    "\n   Compare transportation cost with predicted "
    "delivery time."
)

print(
    "\n6. Continuous Monitoring:"
    "\n   Compare predicted delivery time with actual "
    "delivery time and retrain the model periodically."
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

results = pd.DataFrame({

    "Actual_Delivery_Days":
        y_test.values,

    "Linear_Regression_Prediction":
        np.round(
            linear_pred,
            2
        ),

    "Random_Forest_Prediction":
        np.round(
            rf_pred,
            2
        )

})

results.to_csv(
    "Week4_Model_Predictions.csv",
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)

print(
    "\nBest Model:",
    best_model
)

print(
    "Random Forest MAE:",
    round(rf_mae, 3)
)

print(
    "Random Forest RMSE:",
    round(rf_rmse, 3)
)

print(
    "Random Forest R2:",
    round(rf_r2, 3)
)

print(
    "5-Fold CV MAE:",
    round(cv_mae, 3)
)

print(
    "Most Important Feature:",
    most_important_feature
)

print(
    "New Shipment Predicted Delivery Days:",
    round(new_prediction[0], 2)
)

print("\nWeek 4 analysis completed successfully!")
