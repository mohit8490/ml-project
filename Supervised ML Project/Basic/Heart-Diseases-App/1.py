# Required Libraries :------------------------------------------------------

import joblib
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings

warnings.filterwarnings('ignore')


df = pd.read_csv(r'Machine Learning\Data Processing\Project\Heart\heart.csv')
print(df.head())


# ***********************************************************************
# Data Cleaning
# ***********************************************************************
# we converting the value of 0 for 'RestingBP' and 'Cholesterol' columns because 0 value for these columns in not possible.
# we only take that row for calculating mean value of cholesterol column where cholesterol value is not because 0 value because 0 value increase the no. of rows because these no. of rows can ruin our mean.

ch_mean = df.loc[df['Cholesterol'] != 0, 'Cholesterol'].mean()
df['Cholesterol'] = df['Cholesterol'].replace(0, ch_mean)

bp_mean = df.loc[df['RestingBP'] != 0, 'RestingBP'].mean()
df['RestingBP'] = df['RestingBP'].replace(0, bp_mean)


# *********************************************************************
# Encoding
# *********************************************************************

df_encode = pd.get_dummies(df, drop_first=True, dtype=float)


# *********************************************************************
# Train Test Split
# *********************************************************************

x = df_encode.drop('HeartDisease', axis=1)  
y = df_encode['HeartDisease']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# avoid SettingWithCopy warning
x_train = x_train.copy()
x_test = x_test.copy()


# *********************************************************************
# Standardization
# *********************************************************************

numeric_features = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']  # these are the numeric features in the dataset that we need to standardize before training a machine learning model( beacuse they have numeric data, not like :-  0 or 1, true or false). Standardization is a technique that is used to scale the features of the dataset to have a mean of 0 and a standard deviation of 1. This is important because it helps to improve the performance of the machine learning model by ensuring that all features are on the same scale and have equal importance during the training process. Standardization can also help to reduce the impact of outliers in the dataset and improve the convergence of the optimization algorithm used to train the model.

scaler = StandardScaler()

x_train[numeric_features] = scaler.fit_transform(x_train[numeric_features])
x_test[numeric_features] = scaler.transform(x_test[numeric_features])


# *********************************************************************
# Models
# *********************************************************************

models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Naive Bayes': GaussianNB(),
    'SVM': SVC(),
    'KNN': KNeighborsClassifier()
}

result = []

for name, model in models.items():
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    acc = accuracy_score(y_test, y_pred)
    pre = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    result.append({
        'Model': name,
        'Accuracy': round(acc, 4),
        'Precision': round(pre, 4),
        'Recall': round(rec, 4),
        'F1-Score': round(f1, 4)
    })

print(pd.DataFrame(result))


# here we run all the models and the model with most accuracy is logistics  Regression with accuracy of 0.86, precision of 0.91, recall of 0.85 and f1-score of 0.87
# . So we can say that logistics regression is the best model for this dataset among the models that we have trained.

# we need to convert this model into a pickle file so that we can use it for prediction in future without training the model again and again. We can use the pickle library in python to save the model as a pickle file.

import joblib   
joblib.dump(models['Logistic Regression'], 'heart_disease_model.pkl')  # here we are saving the logistics regression model as a pickle file named 'heart_disease_model.pkl' using joblib library. This will allow us to use the model for prediction in future without training the model again and again.
joblib.dump(scaler, 'scaler.pkl')  # here we are saving the scaler object as a pickle file named 'scaler.pkl' using joblib library. This will allow us to use the scaler object for standardizing the data in future without fitting the scaler again and again.
joblib.dump(x.columns.tolist(), 'columns.pkl')  # here we are saving the columns of the dataset as a pickle file named 'columns.pkl' using joblib library. This will allow us to use the columns of the dataset for prediction in future without having to define the columns again and again.