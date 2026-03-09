# Telecom Customer Churn Prediction

## Project Overview

This project focuses on predicting customer churn for a telecom company using Machine Learning. Customer churn refers to when a customer stops using a company's service. By analyzing customer behavior and service usage, the model predicts whether a customer is likely to churn.

The project includes data preprocessing, exploratory data analysis (EDA), feature encoding, model training, and evaluation using Logistic Regression.

---

## Dataset

The dataset used in this project is the **Telco Customer Churn dataset**. It contains customer demographic information, services used, account information, and whether the customer churned or not.

### Key Features

* Gender
* SeniorCitizen
* Partner
* Dependents
* Tenure
* PhoneService
* InternetService
* Contract
* PaymentMethod
* MonthlyCharges
* TotalCharges

### Target Variable

* **Churn**

  * 0 → Customer stayed
  * 1 → Customer churned

---

## Project Workflow

### 1. Data Cleaning

* Removed unnecessary column `customerID`
* Converted `TotalCharges` to numeric
* Handled missing values using median

### 2. Exploratory Data Analysis (EDA)

Performed EDA to understand the dataset:

* Checked class distribution of churn
* Analyzed numerical feature distributions
* Studied categorical features and their relationship with churn
* Generated correlation heatmap for numeric features

### 3. Feature Encoding

* Converted target variable `Churn` to binary values (0 and 1)
* Applied **One-Hot Encoding** to categorical features using `pd.get_dummies()`

### 4. Train-Test Split

The dataset was divided into:

* **80% training data**
* **20% testing data**

This ensures the model is evaluated on unseen data.

### 5. Model Training

A **Logistic Regression model** was trained using the training dataset to learn patterns related to customer churn.

### 6. Model Evaluation

The model performance was evaluated using:

* Accuracy Score
* Precision
* Recall
* F1 Score
* Classification Report

---

## Model Performance

| Metric                   | Value |
| ------------------------ | ----- |
| Accuracy                 | ~82%  |
| Recall (Churn Detection) | ~60%  |
| F1 Score                 | ~0.64 |

The model performs well in predicting customers who do not churn, while moderately detecting churn customers.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

---

