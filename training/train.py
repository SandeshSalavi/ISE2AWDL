import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import mlflow

# Load dataset
data = pd.read_csv("data/diabetes.csv")

# Features
X = data[['Glucose', 'BMI', 'Age', 'BloodPressure']]

# Target
y = data['Outcome']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Start MLflow
with mlflow.start_run():

    model = RandomForestClassifier()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    mlflow.log_param("model", "RandomForest")

    mlflow.log_metric("accuracy", accuracy)

    print("Accuracy:", accuracy)

# Save model
joblib.dump(model, "app/model.pkl")

print("Model Saved Successfully")