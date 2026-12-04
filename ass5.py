import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
iris = load_iris()
# Create features and target
X =pd.DataFrame(iris.data, columns=iris.feature_names)
y =iris.target
# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42
)

scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# Test different K values
k_values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
accuracy_values = []
for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
accuracy_values.append(accuracy)
print("K =", k, "Accuracy =", accuracy * 100)

best_k = k_values[accuracy_values.index(max(accuracy_values))]
print("\nBest K Value:", best_k)
print("Best Accuracy:", max(accuracy_values) * 100)
# Train final KNN model using best K
model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
final_accuracy = accuracy_score(y_test, y_pred)
print("\nFinal Model Accuracy:", final_accuracy * 100)