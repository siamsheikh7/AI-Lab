
# Experiment No. 11
# Naive Bayes Implementation Using Iris Dataset

# Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Load Iris dataset
iris = load_iris()

X = iris.data
y = iris.target

# Display dataset
df = pd.DataFrame(X, columns=iris.feature_names)
df["Species"] = y

print("First Five Rows of Dataset:")
print(df.head())

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Gaussian Naive Bayes model
model = GaussianNB()

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nNaive Bayes Model Accuracy:")
print(accuracy * 100, "%")

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    )
)

# Predict a new flower
new_flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(new_flower)

print("\nNew Flower Prediction:")
print("Predicted Species:", iris.target_names[prediction[0]])

# Plot Confusion Matrix
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.title("Naive Bayes - Confusion Matrix")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.tight_layout()
plt.savefig("naive_bayes_confusion_matrix.png")
plt.show()

# Plot Feature Distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="petal length (cm)",
    hue="Species",
    bins=15,
    kde=True,
    palette="Set1"
)

plt.title("Naive Bayes - Petal Length Distribution")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("naive_bayes_feature_distribution.png")
plt.show()
