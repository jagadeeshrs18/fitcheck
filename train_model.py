import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import pickle
import os

# Create model directory if it doesn't exist
os.makedirs('model', exist_ok=True)

# Load dataset
df = pd.read_csv('data/heart.csv')

# Preview dataset columns
print(df.columns)

# Map categorical 'Sex' column to numeric
df['Sex'] = df['Sex'].map({'M': 1, 'F': 0})
if df['Sex'].isnull().any():
    raise ValueError("Some 'Sex' values could not be mapped. Check your dataset!")

# Select features
features = ['Age', 'Sex', 'RestingBP', 'Cholesterol']
X = df[features]
y = df['HeartDisease']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Train Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Save model and scaler
with open('model/heart_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('model/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Model and scaler saved successfully.")
