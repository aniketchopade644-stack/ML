from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import precision_score, recall_score, f1_score,accuracy_score
# Load the dataset
iris = load_iris()
X =iris.data
y =iris.target
# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42
)

model = GaussianNB()
model.fit(X_train, y_train)
# Predict the test data
y_pred = model.predict(X_test)
# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")
# Display the results
print("Accuracy:", accuracy * 100)
print("Precision:", precision)
print("Recall:", recall)
print("F1-Score:", f1)
import matplotlib.pyplot as plt
metrics = ["Precision", "Recall", "F1-Score"]
values = [precision, recall, f1]
plt.bar(metrics, values)
plt.title("Naive Bayes Model Performance")
plt.xlabel("Evaluation Metrics")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.grid(axis="y")
plt.show()