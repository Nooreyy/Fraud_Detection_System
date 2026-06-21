# ==========================================================
# Credit Card Fraud Detection - Machine Learning Assessment
# ==========================================================
# Project Objective:
# Build a machine learning model to detect fraudulent credit
# card transactions. The dataset is highly imbalanced, where
# fraud cases are very rare compared to normal transactions.
#
# Workflow:
# 1. Load and explore the dataset.
# 2. Analyze class distribution (Fraud vs Normal).
# 3. Check for missing values and dataset statistics.
# 4. Scale 'Amount' and 'Time' features using StandardScaler.
# 5. Split data into training and testing sets using
#    stratified sampling.
# 6. Handle class imbalance using techniques such as
#    class weights, undersampling, or oversampling.
# 7. Train and compare machine learning models
#    (e.g., Logistic Regression and Random Forest).
# 8. Evaluate models using:
#       - Confusion Matrix
#       - Precision
#       - Recall
#       - F1-Score
#       - ROC-AUC Score
# 9. Select the best-performing model based on its ability
#    to correctly identify fraudulent transactions.
#
# Goal:
# Develop an effective fraud detection system that maximizes
# fraud detection performance rather than relying solely on
# accuracy, which can be misleading for imbalanced datasets.
#
# ==========================================================

#Step 1: Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


#Step 2: Load the dataset
data = pd.read_csv('D:\\1- Noor\\2-SMIT\\7-AI and Data Science\\MidExam\\creditcard.csv')
print("Dataset loaded successfully!")

#Step 3: Explore the dataset
print("***EXPLORING THE DATASET***")
print("First 5 rows of the dataset:")
print(data.head())
print("Dataset Shape:", data.shape) # Check the shape of the dataset
print("Checking for missing values and data types:")
if data.isnull().sum().any():
    print("Missing values found in the dataset.")  
    #clean the dataset by dropping rows with missing values
    data = data.dropna() 
else:
    print("No missing values found in the dataset.")
print(data.info()) # Check for missing values and data types
print("Statistical summary of the dataset:")
print(data.describe()) # Get statistical summary of the dataset

#Step 4: Analyze class distribution
print("CLASS DISTRIBUTION:")
print(data['Class'].value_counts()) # Count of each class (0: Normal, 1: Fraud)
print(data['Class'].value_counts(normalize=True)*100) # Proportion of each class

#Step 5:Visualize Imbalance
print("CLASS DISTRIBUTION VISUALIZATION:")
sns.countplot(x='Class', data=data)
plt.show()


#Step 7: Basic Statistics
print("BASIC STATISTICS FOR 'Amount' AND 'Time':")
print(data[['Amount','Time']].describe())

#Step 8: Scale 'Amount' and 'Time' features
print("SCALING 'Amount' AND 'Time' FEATURES:")
scaler = StandardScaler() #this will standardize the features by removing the mean and scaling to unit variance
# This improves the performance of many machine learning algorithms, especially those that rely on distance calculations.
data['Amount'] = scaler.fit_transform(data['Amount'].values.reshape(-1, 1))
data['Time'] = scaler.fit_transform(data['Time'].values.reshape(-1, 1))

#Step 9: Split data into features and target variable
print("SPLITTING DATA INTO FEATURES AND TARGET VARIABLE:")
X = data.drop('Class', axis=1) # Features
y = data['Class'] # Target variable

#Step 10: Split data into training and testing sets using stratified sampling
print("SPLITTING DATA INTO TRAINING AND TESTING SETS:")
X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y, 
    test_size=0.2, # 20% of the data will be used for testing and 80% for training
    random_state=42, 
    stratify=y
)

#Step 11: Handle class imbalance using class weights
print("HANDLING CLASS IMBALANCE USING CLASS WEIGHTS:")
class_weights = {0: 1, 1: 10} # Assign higher weight to the minority class (Fraud)

#Step 12: Train Logistic Regression model
try:
    print("TRAINING LOGISTIC REGRESSION MODEL...")

    logistic_model = LogisticRegression(
        class_weight=class_weights,
        random_state=42,
        max_iter=2000
    )

    logistic_model.fit(X_train, y_train)

    print("Logistic Regression Training Completed")

except Exception as e:
    print("Error in Logistic Regression Training")
    print(e)

#Step 13: Train Random Forest model
try:
    print("TRAINING RANDOM FOREST MODEL...")

    rf_model = RandomForestClassifier(
        n_estimators=20,
        class_weight=class_weights,
        random_state=42
    )

    rf_model.fit(X_train, y_train)

    print("Random Forest Training Completed")

except Exception as e:
    print("Error in Random Forest Training")
    print(e)


#Step 14: Evaluate Logistic Regression model
try:
    print("EVALUATING LOGISTIC REGRESSION MODEL...")
    y_pred_logistic = logistic_model.predict(X_test)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_logistic))
    print("Classification Report:")
    print(classification_report(y_test, y_pred_logistic))
    print("Precision:", precision_score(y_test, y_pred_logistic))
    print("Recall:", recall_score(y_test, y_pred_logistic))
    print("F1-Score:", f1_score(y_test, y_pred_logistic))
    print(
        "ROC-AUC Score:",
        roc_auc_score(y_test, logistic_model.predict_proba(X_test)[:, 1])
    )
except Exception as e:
    print("Error in Logistic Evaluation")
    print(e)

#Step 15: Evaluate Random Forest model
try:
    print("EVALUATING RANDOM FOREST MODEL...")
    y_pred_rf = rf_model.predict(X_test)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_rf))
    print("Classification Report:")
    print(classification_report(y_test, y_pred_rf))
    print("Precision:", precision_score(y_test, y_pred_rf))
    print("Recall:", recall_score(y_test, y_pred_rf))
    print("F1-Score:", f1_score(y_test, y_pred_rf))
    print(
        "ROC-AUC Score:",
        roc_auc_score(y_test, rf_model.predict_proba(X_test)[:, 1])
    )
except Exception as e:
    print("Error in Random Forest Evaluation")
    print(e)

# Step 16: Save Model and Scaler
joblib.dump(rf_model, "fraud_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model saved successfully!")
print("Scaler saved successfully!")


# Step 17: Load Saved Model
saved_model = joblib.load("fraud_model.pkl")

# Step 18: Prediction Function

def predict_fraud(transaction_data):
    """
    Predict whether a transaction is Fraud or Legitimate.

    Parameters:
    transaction_data : list
    Format:
    [Time, V1, V2, V3, V4, V5, V6, V7, V8, V9,
     V10, V11, V12, V13, V14, V15, V16, V17,
     V18, V19, V20, V21, V22, V23, V24, V25,
     V26, V27, V28, Amount]

    Returns:
    String
    """

    prediction = saved_model.predict([transaction_data])[0]

    if prediction == 1:
        return "🚨 Fraudulent Transaction"
    else:
        return "✅ Legitimate Transaction"

