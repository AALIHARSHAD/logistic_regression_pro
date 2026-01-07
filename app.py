import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ----------------------------------
# Page config
# ----------------------------------
st.set_page_config(page_title="Titanic Logistic Regression", layout="wide")

st.title("🚢 Titanic Survival Prediction (Logistic Regression)")

# ----------------------------------
# Load dataset
# ----------------------------------
df = pd.read_csv("Titanic-Dataset.csv")

st.subheader("📄 Dataset Preview")
st.dataframe(df.head())

st.write("Columns:", df.columns.tolist())

# ----------------------------------
# Drop unnecessary columns
# ----------------------------------
drop_cols = ["PassengerId", "Name", "Ticket", "Cabin"]
df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

# ----------------------------------
# Handle missing values
# ----------------------------------
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

# ----------------------------------
# Encode categorical columns
# ----------------------------------
label_cols = ["Sex", "Embarked"]

for col in label_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# ----------------------------------
# Define features & target
# ----------------------------------
X = df.drop("Survived", axis=1)
y = df["Survived"]

# ----------------------------------
# Feature scaling
# ----------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ----------------------------------
# Train-test split
# ----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42
)

# ----------------------------------
# Train Logistic Regression
# ----------------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# ----------------------------------
# Prediction
# ----------------------------------
y_pred = model.predict(X_test)

# ----------------------------------
# Evaluation
# ----------------------------------
accuracy = accuracy_score(y_test, y_pred)

st.subheader("📊 Model Performance")
st.metric("Accuracy", round(accuracy, 3))

# ----------------------------------
# Confusion Matrix
# ----------------------------------
st.subheader("📌 Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

# ----------------------------------
# Classification Report
# ----------------------------------
st.subheader("📋 Classification Report")
st.text(classification_report(y_test, y_pred))
