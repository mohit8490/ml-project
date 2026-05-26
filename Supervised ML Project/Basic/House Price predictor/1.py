import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


# ---------------------------------
# in this only linear regression is used to predict the house price. in this we need to predict the price of the house based on the features given in the dataset. 
# if we need to predict tha ans. in True/False then we can use classification algorithm. but in this we need to predict the price of the house which is a continuous variable. so we will use regression algorithm.
# ----------------------------------------





# =========================================
# LOAD DATA
# =========================================

df = pd.read_csv(
    r'D:\AIML\Machine Learning\ML Project\Supervised ML Project\Basic\House Price predictor\housing.csv'
)

# =========================================
# HANDLE MISSING VALUES
# =========================================

df['total_bedrooms'] = df['total_bedrooms'].fillna(
    df['total_bedrooms'].mean()
)

print(df.head())

# =========================================
# FEATURE ENGINEERING
# =========================================

df['rooms_per_household'] = (
    df['total_rooms'] / df['households']
)

df['bedrooms_per_room'] = (
    df['total_bedrooms'] / df['total_rooms']
)

df['population_per_household'] = (
    df['population'] / df['households']
)

print(df.head())

# =========================================
# ONE HOT ENCODING
# =========================================

df = pd.get_dummies(
    df,
    columns=['ocean_proximity'],
    drop_first=True,
    dtype='float'
)

# =========================================
# SPLIT FEATURES & TARGET
# =========================================

x = df.drop('median_house_value', axis=1)
y = df['median_house_value']

# =========================================
# TRAIN TEST SPLIT
# =========================================

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================
# FEATURE SCALING
# =========================================

scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# =========================================
# MODEL TRAINING
# =========================================

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model.fit(x_train, y_train)

# =========================================
# PREDICTION
# =========================================

y_pred = model.predict(x_test)

# =========================================
# EVALUATION
# =========================================

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")

print(f"R2 Score              : {r2:.4f}")
print(f"Mean Absolute Error   : {mae:.2f}")
print(f"Root Mean Squared Err : {rmse:.2f}")
adjusted_r2 = 1 - (1 - r2) * (len(y_test) - 1) / (len(y_test) - x_test.shape[1] - 1)
print(f"adjusted R2 Score              : {adjusted_r2:.4f}")

# =========================================
# ACTUAL VS PREDICTED
# =========================================

comparison = pd.DataFrame({
    'Actual Price': y_test.values,
    'Predicted Price': y_pred
})

print("\n========== SAMPLE PREDICTIONS ==========")
print(comparison.head(10))



# =========================================
# VISUALIZATION
# =========================================

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")

plt.title("Actual vs Predicted House Prices")

# plt.show()
