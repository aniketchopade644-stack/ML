import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

data = {
    'Study_Hours': [1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
                    6, 7, 7, 8, 8, 9, 9, 10, 10, 11],
    'Attendance': [50, 55, 60, 60, 65, 65, 70, 70, 75, 75,
                   80, 80, 85, 85, 90, 90, 92, 95, 96, 98],
    'Marks': [30, 35, 38, 40, 42, 45, 48, 52, 55, 58,
               60, 65, 68, 72, 75, 80, 82, 88, 90, 95]
}

df = pd.DataFrame(data)

# 2. Display Dataset
print("Student Dataset:")
print(df.head())

X = df[['Study_Hours', 'Attendance']]
y = df['Marks']

# 4. Split Dataset into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# 5. Train Machine Learning Model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Predict Results
y_pred = model.predict(X_test)
# 7. Evaluate Model Performance
print("\nModel Evaluation:")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
