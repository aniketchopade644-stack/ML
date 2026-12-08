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


import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 1. Load Dataset
iris = load_iris()
X = iris.data
y = iris.target

# 2. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# 3. Try Different K Values
k_values = range(1, 11)
accuracy = []

for k in k_values:

    # Create KNN Model
    model = KNeighborsClassifier(n_neighbors=k)

    # Train Model
    model.fit(X_train, y_train)

    # Predict Results
    y_pred = model.predict(X_test)

    # Calculate Accuracy
    acc = accuracy_score(y_test, y_pred)
    accuracy.append(acc)

    print("K =", k, "Accuracy =", acc)

# 4. Plot Accuracy vs K
plt.plot(k_values, accuracy, marker='o')
plt.xlabel("K Values")
plt.ylabel("Accuracy")
plt.title("Accuracy vs K")
plt.grid()
plt.show()
