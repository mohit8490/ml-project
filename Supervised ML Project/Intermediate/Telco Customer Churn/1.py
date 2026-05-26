import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# =========================================================
# Load Dataset
# =========================================================

df = pd.read_csv(
    'Machine Learning\\ML Project\\Supervised ML Project\\Intermediate\\Telco Customer Churn\\customer_churn.csv'
)


# =========================================================
# Basic Information About Dataset
# =========================================================

# print(df.head())

# print(df.info())

# print(df.describe())

# print(df.columns)

# print(df.isnull().sum())


# =========================================================
# Data Cleaning
# =========================================================

# Remove unnecessary column
df.drop(['customerID'], axis=1, inplace=True)


# here we can see that 'TotalCharges' column has
# 11 missing values and it is of object datatype.
# We will convert it to numeric datatype and
# fill the missing values with mean value.

# Convert 'TotalCharges' column to numeric datatype
df['TotalCharges'] = pd.to_numeric(
    df['TotalCharges'],
    errors='coerce'
)


# Fill missing values in 'TotalCharges' with mean value
df['TotalCharges'] = df['TotalCharges'].fillna(
    df['TotalCharges'].mean()
)


# Check missing values after cleaning
# print(df.isnull().sum())


# =========================================================
# Encoding Categorical Variables
# =========================================================

# Convert target column into binary values
df['Churn'] = df['Churn'].map({
    'Yes': 1,
    'No': 0
})


# Convert categorical columns into dummy variables
df = pd.get_dummies(
    df,
    drop_first=True
)


# Display first 5 rows
# print(df.head())


# =========================================================
# Convert Boolean Columns to Integer
# =========================================================

bool_cols = df.select_dtypes(
    include='bool'
).columns


df[bool_cols] = df[bool_cols].astype(int)


# =========================================================
# Split Dataset into Features and Target Variable
# =========================================================

x = df.drop('Churn', axis=1)

y = df['Churn']


# =========================================================
# Step 1 : Feature Importance using Random Forest
# =========================================================

from sklearn.ensemble import RandomForestClassifier


# Create Random Forest model
rf = RandomForestClassifier(
    random_state=42
)


# Train model
rf.fit(x, y)


# Get feature importance
importance = rf.feature_importances_


# Create DataFrame for feature importance
feature_importance = pd.DataFrame({
    'Feature': x.columns,
    'Importance': importance
})


# Sort features based on importance
feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)


# Display top important features
# print(feature_importance.head(15))


# =========================================================
# Step 2 : Visualize Important Features
# =========================================================

plt.figure(figsize=(12, 7))

sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_importance.head(15)
)

plt.title("Top 15 Important Features")

# plt.show()


# =========================================================
# Step 3 : Select Important Features
# =========================================================

important_features = feature_importance[
    feature_importance['Importance'] > 0.01
]


selected_columns = important_features['Feature']


# Keep only important features
x = x[selected_columns]




# =========================================================
# Step 4 : Train Test Split
# =========================================================

from sklearn.model_selection import train_test_split


x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)


# =========================================================
# Step 5 : Feature Scaling
# =========================================================

from sklearn.preprocessing import StandardScaler


scaler = StandardScaler()


x_train = scaler.fit_transform(x_train)

x_test = scaler.transform(x_test)


# After scaling, check x_train
x_train_check = pd.DataFrame(x_train, columns=selected_columns)
print(x_train_check.head())


# =========================================================
# Step 6 : Import Machine Learning Models
# =========================================================

from sklearn.linear_model import LogisticRegression

from sklearn.tree import DecisionTreeClassifier

from sklearn.naive_bayes import GaussianNB

from sklearn.svm import SVC

from sklearn.neighbors import KNeighborsClassifier


# =========================================================
# Step 7 : Import Evaluation Metrics
# =========================================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# =========================================================
# Step 8 : Create Models Dictionary
# =========================================================

models = {

    'Logistic Regression': LogisticRegression(),

    'Decision Tree': DecisionTreeClassifier(),

    'Naive Bayes': GaussianNB(),

    'SVM': SVC(),

    'KNN': KNeighborsClassifier()

}


# =========================================================
# Step 9 : Train and Evaluate All Models
# =========================================================

result = []


for name, model in models.items():

    # Train model
    model.fit(x_train, y_train)


    # Prediction
    y_pred = model.predict(x_test)


    # Evaluation metrics
    acc = accuracy_score(y_test, y_pred)

    pre = precision_score(y_test, y_pred)

    rec = recall_score(y_test, y_pred)

    f1 = f1_score(y_test, y_pred)


    # Store results
    result.append({

        'Model': name,

        'Accuracy': round(acc, 4),

        'Precision': round(pre, 4),

        'Recall': round(rec, 4),

        'F1-Score': round(f1, 4)

    })


# =========================================================
# Step 10 : Create Result DataFrame
# =========================================================

result_df = pd.DataFrame(result)


# Sort models based on highest accuracy
result_df = result_df.sort_values(
    by='Accuracy',
    ascending=False
)


# Display final results
print(result_df)


# =========================================================
# Step 11 : Best Model
# =========================================================

best_model = result_df.iloc[0]


print("\nBest Performing Model :")

print(best_model)