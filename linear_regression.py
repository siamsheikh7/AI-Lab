
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Step 1: Create Dataset
data = {
    'Study_Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Marks': [35, 40, 45, 50, 55, 65, 70, 75, 85, 95]
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)

# Step 2: Define Input and Output
X = df[['Study_Hours']]
y = df['Marks']

# Step 3: Split Dataset into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Create Linear Regression Model
model = LinearRegression()

# Step 5: Train the Model
model.fit(X_train, y_train)

# Step 6: Predict Values
y_pred = model.predict(X_test)

print("\nActual Marks:")
print(y_test.values)

print("\nPredicted Marks:")
print(y_pred)

# Step 7: Model Evaluation
print("\nModel Evaluation:")
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Step 8: Display Regression Equation
print("\nLinear Regression Equation:")
print("Y =", model.coef_[0], "* X +", model.intercept_)

# Step 9: Predict Marks for 7 Study Hours
new_data = pd.DataFrame({'Study_Hours': [7]})
predicted_marks = model.predict(new_data)

print("\nPredicted Marks for 7 Study Hours:")
print(predicted_marks[0])

# Step 10: Visualize Linear Regression
plt.figure(figsize=(8, 5))

plt.scatter(X, y, color='blue', label='Actual Data')

plt.plot(
    X,
    model.predict(X),
    color='red',
    label='Regression Line'
)

plt.title("Linear Regression: Study Hours vs Marks")
plt.xlabel("Study Hours")
plt.ylabel("Exam Marks")
plt.legend()
plt.grid(True)

plt.savefig("linear_regression.png", dpi=300)
plt.show()

print("\nLinear Regression Completed Successfully!")
