
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Load Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=5
)

# Try Different K Values
k_values = range(1, 11)
accuracy = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    accuracy.append(acc)
    print("K =", k, "Accuracy =", acc)

# Plot Graph
plt.plot(k_values, accuracy, marker='o')
plt.xlabel("K Values")
plt.ylabel("Accuracy")
plt.title("Accuracy vs K")
plt.grid()
plt.show()
