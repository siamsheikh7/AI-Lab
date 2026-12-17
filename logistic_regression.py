
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 1: Create Dataset
data = {
    'Study_Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                    1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5],
    'Result': [0, 0, 0, 0, 1, 1, 1, 1, 1, 1,
               0, 0, 0, 0, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)

# Step 2: Define Input and Output
X = df[['Study_Hours']]
y = df['Result']

# Step 3: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 4: Create Logistic Regression Model
model = LogisticRegression()

# Step 5: Train the Model
model.fit(X_train, y_train)

# Step 6: Predict Results
y_pred = model.predict(X_test)

print("\nActual Results:")
print(y_test.values)

print("\nPredicted Results:")
print(y_pred)

# Step 7: Model Evaluation
print("\nModel Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Step 8: Predict New Student Result
new_student = pd.DataFrame({'Study_Hours': [4]})
prediction = model.predict(new_student)

print("\nPrediction for 4 Study Hours:")

if prediction[0] == 1:
    print("Student will Pass")
else:
    print("Student will Fail")

# Step 9: Visualize Logistic Regression
x_values = np.linspace(0, 11, 200).reshape(-1, 1)

probabilities = model.predict_proba(x_values)[:, 1]

plt.figure(figsize=(8, 5))

plt.scatter(
    X['Study_Hours'],
    y,
    color='blue',
    label='Actual Data'
)

plt.plot(
    x_values,
    probabilities,
    color='red',
    label='Logistic Regression Curve'
)

plt.axhline(y=0.5, color='green', linestyle='--',
            label='Decision Threshold')

plt.title("Logistic Regression: Student Pass/Fail")
plt.xlabel("Study Hours")
plt.ylabel("Probability of Passing")
plt.legend()
plt.grid(True)

plt.savefig("logistic_regression.png", dpi=300)
plt.show()

print("\nLogistic Regression Completed Successfully!")
