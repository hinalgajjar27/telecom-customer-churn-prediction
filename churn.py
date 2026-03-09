import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,classification_report

df = pd.read_csv("Telcom-Customer-Churn.csv")
print(df.head())
print(df.shape)
print(df.info())
df.drop("customerID",axis=1,inplace=True)
print(df.duplicated().sum())
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"],errors="coerce")
print(df.describe())
print("Null Values available in TotalCharges : ",df["TotalCharges"].isnull().sum())
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
print("After filling null values in TotalCharges: ",df["TotalCharges"].isnull().sum())
df["SeniorCitizen"] = df["SeniorCitizen"].astype("category")
print(df.dtypes)

# Analyze Churn Distribution
#print(df["Churn"].value_counts())
print(df["Churn"].value_counts(normalize=True)*100)
sns.countplot(x="Churn",data=df)
plt.title("Churn Distribution")
plt.show()

# Plot Numeric Distribution
num_cols = df.select_dtypes(include=["int64","float64"]).columns
print(num_cols)
for col in num_cols:
    plt.figure()
    sns.histplot(df[col],kde=True)
    plt.title("Distribution of " + col)
    plt.show()

# Categorical vs Churn Analysis
cat_cols = df.select_dtypes(include=["object","category"]).columns
print(cat_cols)
for col in cat_cols:
    if col != "Churn":
        churn_table = pd.crosstab(df[col],df["Churn"],normalize="index")*100
        print("\nFeature:",col)
        print(churn_table)

# Bivariate Analysis (Numerical vs Churn)
for col in num_cols:
    plt.figure()
    sns.boxplot(x="Churn",y=col,data=df)
    plt.title(f"{col} vs Churn")
    plt.show()

# Numerical vs Numerical (Correlation)
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(numeric_only=True),annot=True,cmap="coolwarm")
plt.show()

# Feature Encoding
df["Churn"] = df["Churn"].map({"No":0,"Yes":1}) 
print("After Encoding : ",df["Churn"].value_counts())

# get dummies convert categorical into numeric using one hot encoding
df = pd.get_dummies(df,drop_first=True)
print(df.dtypes)

# Separates Featured
X = df.drop("Churn",axis=1)
y = df["Churn"]

# Train-Test Split
X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)
print(X_train.shape)
print(X_test.shape)

# Create & train the Model

model = LogisticRegression(max_iter=5000)
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
print("Predictions:",y_pred)

# Evaluate Model
print("Accuracy:",accuracy_score(y_test,y_pred))
print(classification_report(y_test,y_pred))
