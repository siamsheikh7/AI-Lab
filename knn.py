
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 1: Load Iris Dataset
iris = load_iris()

df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['Species'] = iris.target

print("Original Dataset:")
print(df.head(10))

# Step 2: Define Input and Output
X = df.drop('Species', axis=1)
y = df['Species']

# Step 3: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 4: Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 5: Create KNN Model
knn = KNeighborsClassifier(n_neighbors=5)

# Step 6: Train the Model
knn.fit(X_train, y_train)

# Step 7: Predict Results
y_pred = knn.predict(X_test)

print("\nActual Species:")
print(y_test.values)

print("\nPredicted Species:")
print(y_pred)

# Step 8: Model Evaluation
print("\nModel Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
))

# Step 9: Predict New Flower
new_flower = [[5.1, 3.5, 1.4, 0.2]]

new_flower_scaled = scaler.transform(new_flower)

prediction = knn.predict(new_flower_scaled)

print("\nNew Flower Prediction:")
print("Predicted Species:", iris.target_names[prediction[0]])

# Step 10: Visualize KNN Results
plt.figure(figsize=(8, 5))

plt.scatter(
    X_test[:, 0],
    X_test[:, 1],
    c=y_pred,
    cmap='viridis',
    edgecolors='black'
)

plt.title("KNN Classification Results")
plt.xlabel("Scaled Sepal Length")
plt.ylabel("Scaled Sepal Width")
plt.colorbar(label="Predicted Species")

plt.savefig("knn_results.png", dpi=300)
plt.show()

print("\nKNN Implementation Completed Successfully!")
