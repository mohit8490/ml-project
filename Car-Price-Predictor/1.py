
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr


warnings.filterwarnings('ignore')


df = pd.read_csv(r'D:\files.py\Machine Learning\Data Processing\Project\Insurance\insurance.csv')





# EDA _______________________________

# # 1. Reading the data

# # check the shape of df in this we can see the number of rows and columns in df
# print(df.shape)

# # check the first 5 rows of df in this we can see the data in the dataframe
# print(df.head())

# # check the info of df in this we can see the data types of each column and also check for null values
# print(df.info())

# # check the statistical summary of df in this we can see the count, mean, std, min, 25%, 50%, 75% and max values of each column
# print(df.describe())



# # 2. checking for null values
# print(df.isnull().sum())



# # 3. Visualization of numeric features. for numeric features we can use histplot to visualize the distribution of each numeric feature in the dataset. This will help us understand the distribution of each feature and how it may affect our model's performance when predicting charges.
# numeric_features = ['age', 'bmi', 'children', 'charges']
# for feature in numeric_features:
#     plt.figure(figsize=(6, 4))
#     sns.histplot(df[feature], kde=True, bins = 20)
#     plt.title(f'Distribution of {feature}')
#     plt.xlabel(feature)
#     plt.ylabel('count')
#     plt.show()


# # Distribution of children. for children column we can see that there are more people with 0 children than people with 1, 2, 3 or more children. This is important to note as it may affect the model's performance when predicting charges for people with different number of children.
# # we use countplot to visualize the distribution of children column. The countplot will show us the count of people with 0, 1, 2, 3 or more children in the dataset. This will help us understand the imbalance in the dataset and how it may affect our model's performance.
# sns.countplot(x=df['children'])
# plt.title('Distribution of Children')
# plt.xlabel('Number of Children')
# plt.ylabel('Count')
# plt.show()


# # Distribution of sex. for sex column we can see that there are more females than males in the dataset. This is important to note as it may affect the model's performance when predicting charges for different sexes.
# # we use countplot to visualize the distribution of sex column. The countplot will show us the count of males and females in the dataset. This will help us understand the imbalance in the dataset and how it may affect our model's performance.
# sns.countplot(x=df['sex'])
# plt.title('Distribution of Sex')
# plt.xlabel('Sex')
# plt.ylabel('Count')
# plt.show()


# # Distribution of smoker. for smoker column we can see that there are more non-smokers than smokers in the dataset. This is important to note as it may affect the model's performance when predicting charges for smokers vs non-smokers.
# # we use countplot to visualize the distribution of smoker column. The countplot will show us the count of smokers and non-smokers in the dataset. This will help us understand the imbalance in the dataset and how it may affect our model's performance.
# sns.countplot(x=df['smoker'])
# plt.title('Distribution of Smoker')
# plt.xlabel('Smoker')
# plt.ylabel('Count')
# plt.show()


# # by use boxplot wew can see that outliers are present in age, bmi and charges columns. Outliers can affect the performance of our model when predicting charges. We can use boxplot to visualize the outliers in each numeric feature in the dataset. This will help us understand the distribution of each feature and how it may affect our model's performance when predicting charges.
# for col in numeric_features:
#     plt.figure(figsize=(6, 4))
#     sns.boxplot(x=df[col])
#     plt.title(f'Boxplot of {col}')
#     plt.xlabel(col)
#     plt.show()



# # finally use heatmap to visualize the correlation between numeric features in the dataset. This will help us understand the relationship between each feature and how it may affect our model's performance when predicting charges.
# plt.figure(figsize=(8, 6))
# sns.heatmap(df.corr(numeric_only=True), annot=True)
# plt.title('Correlation Heatmap')
# plt.show()




# 4.  Data cleaning and Preprocessing _______________________________

df_cleaned = df.copy()

# removing duplicates
df_cleaned.drop_duplicates(inplace=True)

# handle null values.
df_cleaned.dropna(inplace=True)

# converting string values to numeric values(0/1) using label encoding
df_cleaned['sex'] = df_cleaned['sex'].map({'male': 0, 'female': 1})
df_cleaned['smoker'] = df_cleaned['smoker'].map({'no': 0, 'yes': 1})

# handle differnet kind of string more than 2 categories using one hot encoding
df_cleaned['region'].value_counts()  # this will show us the count of each category in region column
df_cleaned = pd.get_dummies(df_cleaned, columns=['region'], drop_first=True)  # it will create new columns for each category in region column and drop the first column to avoid multicollinearity


# if we want to change the name of column the we can do it.
df_cleaned.rename(columns={
    'sex': 'isFemale', 
    'smoker': 'isSmoker'}, 
inplace=True)

# print(df_cleaned.head())



# 5. Feature Encoding and Scaling _______________________________   

# feature Encoding :---
# creating new column bmi_category based on the values of bmi column. This will help us understand the distribution of bmi in the dataset and how it may affect our model's performance when predicting charges.
bmi = df_cleaned['bmi']
def categorize_bmi(bmi):
    if bmi < 18.5:
        return 'Underweight'
    elif 18.5 <= bmi < 25:
        return 'Normal weight'
    elif 25 <= bmi < 30:
        return 'Overweight'
    else:
        return 'Obese'
df_cleaned['bmi_category'] = df_cleaned['bmi'].apply(categorize_bmi)

# orrr
# df_cleaned['bmi_category'] = pd.cut(
#     df_cleaned['bmi'], 
#     bins=[0, 18.5, 25, 30, np.inf], 
#     labels=['Underweight', 'Normal weight', 'Overweight', 'Obese']
# )

# finally we have bmi_category column. but problem is that it is a string column and we need to convert it into numeric values. here there are more than two categories so we use one hot encoding. This will help us understand the distribution of bmi_category in the dataset and how it may affect our model's performance when predicting charges.
df_cleaned = pd.get_dummies(df_cleaned, columns=['bmi_category'], drop_first=False)  # it will create new columns for each category in bmi_category column and drop the first column to avoid multicollinearity
# print(df_cleaned.head())


# feature Scaling :---
# standardization.....

# here we have age and bmi columns which are numeric features and they have different scales. so we need to scale them before training our model. we can use standardization to scale these features. standardization will transform the data to have a mean of 0 and a standard deviation of 1. this will help our model to converge faster and perform better when predicting charges.
# we change the value og age and bmi colum into 0 to 1 using standardization.

scaler = StandardScaler()
df_cleaned[['age', 'bmi']] = scaler.fit_transform(df_cleaned[['age', 'bmi']])




#  6. Feature Selection _______________________________
# ***********************
#  pearson correlation calculation
# *************************
# finding the correlation between all columns and charges. beacuse charges is our target variable and age is one of the important features in our dataset. by calculating the pearson correlation coefficient between age and charges, we can understand the strength and direction of the linear relationship between these two variables. this will help us understand how age affects charges and how it may affect our model's performance when predicting charges.

selected_features = ['age', 'bmi', 'children', 'isFemale', 'isSmoker', 'region_northwest', 'region_southeast', 'region_southwest', 'bmi_category_Normal weight', 'bmi_category_Overweight', 'bmi_category_Obese']

# it gives the ralationship b/w charges and other features. but it gives in dictionary format.
correlation = {
    feature: pearsonr(df_cleaned[feature], df_cleaned['charges'])[0] 
    for feature in selected_features
}

# converting the correlation dictionary into a dataframe for better visualization and understanding.
correlation_df = pd.DataFrame(list(correlation.items()), columns=['Feature', 'Pearson Correlation with Charges'])
# sort the dataframe based on the absolute value of the correlation coefficient in descending order to see which features have the strongest correlation with charges.
correlation_df.sort_values(by='Pearson Correlation with Charges', ascending=False, inplace=True)
# print(correlation_df)





# ************************************
# now we use chi-square test to find the relationship between categorical features and charges. chi-square test is a statistical test used to determine if there is a significant association between two categorical variables. in our case we want to find the relationship between categorical features and charges. we can use chi-square test to find the relationship between categorical features and charges. this will help us understand how categorical features affect charges and how it may affect our model's performance when predicting charges.
# Your target:
# charges → continuous (numeric)

# Chi-square works for:
# categorical vs categorical

# so we need to convert our target variable into categorical variable. we can do this by creating bins for charges column. this will help us understand the distribution of charges in the dataset and how it may affect our model's performance when predicting charges.
df_cleaned['charges_category'] = pd.qcut(df_cleaned['charges'], q=3, labels=['low', 'medium', 'high'])

cat_features = ['isFemale', 'isSmoker', 'region_northwest', 'region_southeast', 'region_southwest', 'bmi_category_Normal weight', 'bmi_category_Overweight', 'bmi_category_Obese']
from scipy.stats import chi2_contingency

alpha = 0.05
chi2_results = {}

# performing chi-sqaure test :----
for feature in cat_features:
    contingency = pd.crosstab(df_cleaned[feature], df_cleaned['charges_category'])
    chi2_stat, p_val, _, _ = chi2_contingency(contingency)
    decision = 'Reject Null Hypothesis(keep feature)' if p_val < alpha else 'Fail to Reject Null Hypothesis. (Drop the feature)'
    chi2_results[feature] = {
        'Chi2 Statistic': chi2_stat,
        'P-value': p_val,
        'Decision': decision
    }
# it gives result in dictionary format. we can convert it into dataframe for better visualization and understanding.
chi2_df = pd.DataFrame.from_dict(chi2_results, orient='index')
chi2_df = chi2_df.sort_values(by='P-value')
# print(chi2_df)

# the column which reject null hypothesis are important for our model and the column which fail to reject null hypothesis are not important for our model. 
# so we keep that feature which reject null hypothesis and drop the feature which fail to reject null hypothesis. in our case we keep isSmoker, region_northwest, region_southeast, region_southwest, bmi_category_Normal weight, bmi_category_Overweight, bmi_category_Obese and drop isFemale feature. this will help us improve our model's performance when predicting charges.



# finally we have selected the features which are important for our model and we can drop the features which are not important for our model. this will help us improve our model's performance when predicting charges.
# This are the final dataframe which we will use to train our model. we have selected the features which are important for our model and dropped the features which are not important for our model. this will help us improve our model's performance when predicting charges.

final_df = df_cleaned[['age', 'bmi','children', 'isSmoker', 'region_southeast', 'bmi_category_Obese','charges']]
final_df = final_df.astype(float)  # converting all columns to float data type for better performance of our model when predicting charges.


# --------------------------------------------------------------------------
# Now We Will train and test our model using final dataframe.
# --------------------------------------------------------------------------

# we use 80% of data for training and 20% of data for testing. this will help us evaluate our model's performance on unseen data when predicting charges.

from sklearn.model_selection import train_test_split

# target(o/p)(predicted variable) is charges and 
# features(i/p) are age, bmi, children, isSmoker, region_southeast and bmi_category_Obese. so we will split our data into features and target variable.
# target variable(charges) = y

x = final_df[['age', 'bmi','children', 'isSmoker', 'region_southeast', 'bmi_category_Obese']]  # features
#orrrr
# x = final_df.drop('charges', axis=1)  # from df drop charges column and rest is my input variables(features)


y = final_df['charges']  # target variable


# Split the data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)



# making model using linear regression algorithm and training the model on training data and testing the model on testing data. this will help us evaluate our model's performance on unseen data when predicting charges.
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(x_train, y_train)  # training the model on training data
y_pred = model.predict(x_test)  # testing the model on testing data



# -----------------------------------------------------
# Model Evaluation techniques
# ------------------------------------------------------------
# ------------------------------------
# for comparing and checking the prediction value we need to understand performance matrix


from sklearn.metrics import r2_score

r2 = r2_score(y_test,y_pred)

n = x_test.shape[0]  # number of samples in testing data (no. of rows in testing data)
p = x_test.shape[1]  # number of features in testing data (no. of columns in testing data)


# here there is no any dirct method to calculate adjusted r2 score in sklearn library. so we can calculate it manually using the formula of adjusted r2 score. the formula of adjusted r2 score is:

adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

print(f'R2 Score: {r2}')
print(f'Adjusted R2 Score: {adjusted_r2}')

