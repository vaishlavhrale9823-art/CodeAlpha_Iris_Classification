# ==========================================
# Iris Flower Classification - FINAL CODE
# ==========================================

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset (match your file name exactly)
df = pd.read_csv("Iris.csv")

# Preview Data
print("----- Dataset Preview -----")
print(df.head())

# Dataset Info
print("\n----- Dataset Info -----")
print(df.info())

# Missing Values
print("\n----- Missing Values -----")
print(df.isnull().sum())

# Show Column Names (for safety)
print("\nColumns:", df.columns)

# Data Visualization
print("\nShowing pairplot graph...")
sns.pairplot(df, hue="Species")
plt.show()

# Prepare Data
from sklearn.model_selection import train_test_split

# Drop unnecessary column 'Id'
X = df.drop(["Species", "Id"], axis=1)
y = df["Species"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
from sklearn.metrics import accuracy_score, classification_report

print("\n----- Model Accuracy -----")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\n----- Classification Report -----")
print(classification_report(y_test, y_pred))

# Custom Prediction
print("\n----- Custom Prediction -----")
sample = [[5.1, 3.5, 1.4, 0.2]]
prediction = model.predict(sample)

print("Predicted Species:", prediction[0])