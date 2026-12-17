
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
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

# Step 4: Create Decision Tree Model
model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=3,
    random_state=42
)

# Step 5: Train the Model
model.fit(X_train, y_train)

# Step 6: Predict Results
y_pred = model.predict(X_test)

print("\nActual Species:")
print(y_test.values)

print("\nPredicted Species:")
print(y_pred)

# Step 7: Model Evaluation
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

# Step 8: Predict New Flower
new_flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(new_flower)

print("\nNew Flower Prediction:")
print("Predicted Species:", iris.target_names[prediction[0]])

# Step 9: Visualize Decision Tree
plt.figure(figsize=(16, 9))

plot_tree(
    model,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True,
    rounded=True,
    fontsize=9
)

plt.title("Decision Tree Classification")
plt.savefig("decision_tree.png", dpi=300, bbox_inches='tight')
plt.show()

# Step 10: Visualize Prediction Results
plt.figure(figsize=(8, 5))

plt.scatter(
    X_test.iloc[:, 0],
    X_test.iloc[:, 1],
    c=y_pred,
    cmap='viridis',
    edgecolors='black'
)

plt.title("Decision Tree Prediction Results")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Sepal Width (cm)")
plt.colorbar(label="Predicted Species")

plt.savefig("decision_tree_results.png", dpi=300)
plt.show()

print("\nDecision Tree Implementation Completed Successfully!")
