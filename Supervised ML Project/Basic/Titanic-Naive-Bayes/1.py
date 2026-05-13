import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import warnings

warnings.filterwarnings('ignore')

df = sns.load_dataset('titanic')


# here is the dataset of tianic, in whic various featiure are there.
# we need to predict that which passenger will survive and which will not survive based on the features of the passengers.


df.head()
#     survived  pclass     sex   age  sibsp  parch     fare embarked  class    who  adult_male deck  embark_town alive  alone
# 0         0       3    male  22.0      1      0   7.2500        S  Third    man        True  NaN  Southampton    no  False
# 1         1       1  female  38.0      1      0  71.2833        C  First  woman       False    C    Cherbourg   yes  False
# 2         1       3  female  26.0      0      0   7.9250        S  Third  woman       False  NaN  Southampton   yes   True
# 3         1       1  female  35.0      1      0  53.1000        S  First  woman       False    C  Southampton   yes  False
# 4         0       3    male  35.0      0      0   8.0500        S  Third    man        True  NaN  Southampton    no   True

df.columns
# Index(['survived', 'pclass', 'sex', 'age', 'sibsp', 'parch', 'fare',
#        'embarked', 'class', 'who', 'adult_male', 'deck', 'embark_town',
#        'alive', 'alone'],
#       dtype='str')

df.info()
#   Column       Non-Null Count  Dtype   
# ---  ------       --------------  -----   
#  0   survived     891 non-null    int64   
#  1   pclass       891 non-null    int64   
#  2   sex          891 non-null    str     
#  3   age          714 non-null    float64 
#  4   sibsp        891 non-null    int64   
#  5   parch        891 non-null    int64   
#  6   fare         891 non-null    float64 
#  7   embarked     889 non-null    str     
#  8   class        891 non-null    category   drop this column because it is just a duplicate of the 'pclass' column, which indicates the passenger class (1st, 2nd, or 3rd).  we can drop this column because it is just a duplicate of the 'pclass' column, which indicates the passenger class (1st, 2nd, or 3rd).
#  9   who          891 non-null    str        it also show gender of the passengers, which is also a categorical variable.  we can drop this column because we already have   
#  10  adult_male   891 non-null    bool       we also drop this column because we already have the 'who' column, which indicates whether the passenger is an adult male or not.  we can drop this column because we already have the 'who' column, which indicates whether the passenger is an adult
#  11  deck         203 non-null    category   here very large no. null values, so we can drop this column.
#  12  embark_town  889 non-null    str        we also drop this column because we already have the 'embarked' column.
#  13  alive        891 non-null    str        we also drop this column because we already have the 'survived' column.
#  14  alone        891 non-null    bool 

# drop the columns which are not useful for our analysis
df.drop(['class', 'who', 'adult_male', 'deck', 'embark_town', 'alive'], axis=1, inplace=True)


# -------------------------------
# HANDLE MISSING VALUES (FIXED)
# -------------------------------
df['age'] = df['age'].fillna(df['age'].mean())
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
# orrr we can also drop the rows which have null values in the age and embarked columns.
# df.dropna(subset=['age', 'embarked'], inplace=True)

# -------------------------------
# ENCODING (BETTER)
# -------------------------------
# now we need to do encoding of the categorical variables like :- sex, embarked, alone.
df['sex'] = df['sex'].map({'male': 0, 'female': 1})
df['alone'] = df['alone'].astype(int) # in alone T/F convert into int => True = 1, False = 0.

# one-hot encoding (correct way)
df = pd.get_dummies(df, columns=['embarked'], drop_first=True)



# -------------------------------
# FINAL SAFETY CHECK (VERY IMPORTANT)
# -------------------------------
print("Missing values:\n", df.isnull().sum())  # convert all columns to float type

# now we will split the data into features and target variable.
X = df.drop('survived', axis=1)  # features
y = df['survived']  # target variable

# now we will split the data into training and testing sets.
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# we use Naive bayes theoram
from sklearn.naive_bayes import GaussianNB
model = GaussianNB()

model.fit(X_train, y_train)

# now we will make predictions on the test set and evaluate the model's performance.
y_pred = model.predict(X_test)



#--------------------------------------------------------
# evaluation of classification model (logistic regression).
#--------------------------------------------------------------------

# we evalute the classifcation regressin(logistics regression) using confusion matrix,
# for linear regression we evalute the model using r2 score, mean absolute error, mean squared error etc.


# confusion matrix
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# 4th Regression -> Naive Bayes, in this accuracy = 77 % which is not more than logistics regressio and KNN regression.