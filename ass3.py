
import pandas as pd
import numpy as np

# 1. Create Student Dataset
data = {
    'Name': ['Amit', 'Rahul', 'Sneha', 'Priya', 'Rohan'],
    'Age': [20, 21, np.nan, 22, 20],
    'Gender': ['Male', 'Male', 'Female', 'Female', 'Male'],
    'Marks': [80, np.nan, 75, 90, 85]
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)
print(df.isnull().sum())

# 2. Handle Missing Values
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Marks'] = df['Marks'].fillna(df['Marks'].mean())

print("\nAfter Handling Missing Values:")
print(df)

# 3. Normalization (Min-Max Scaling)
df['Marks'] = (df['Marks'] - df['Marks'].min()) / (df['Marks'].max() - df['Marks'].min())

print("\nAfter Normalization:")
print(df)

# 4. Encoding Categorical Variables
df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})

print("\nAfter Encoding:")
print(df)

# 5. Final Dataset
print("\nFinal Preprocessed Dataset:")
print(df)
