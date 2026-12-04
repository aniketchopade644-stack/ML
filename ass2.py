import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
data = {
'Study_Hours': [1, 2, 2, 3, 3, 4, 4, 2, 3, 4,
6, 7, 7, 8, 8, 9, 9, 10, 6, 8],
'Practice_Tests': [2, 2, 3, 2, 3, 3, 4, 4, 4, 2,
6, 7, 8, 7, 8, 9, 10, 9, 7, 10],
'Result': ['Fail', 'Fail', 'Fail', 'Fail', 'Fail',
'Fail', 'Fail', 'Fail', 'Fail', 'Fail',
'Pass', 'Pass', 'Pass', 'Pass', 'Pass',
'Pass', 'Pass', 'Pass', 'Pass', 'Pass']
}

df = pd.DataFrame(data)

df.to_csv('student_performance.csv', index=False)

df = pd.read_csv('student_performance.csv')
# Display dataset
print("Student Performance Dataset:")
print(df)
# Select input features and output
X =df[['Study_Hours', 'Practice_Tests']]
y =df['Result']
# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42, stratify=y
)
# Create KNN model
model = KNeighborsClassifier(n_neighbors=3)
# Train the model
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("\nActual Results:", list(y_test))
print("Predicted Results:", list(y_pred))
print("Model Accuracy:", accuracy * 100, "%")