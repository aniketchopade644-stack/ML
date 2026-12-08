
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Create Student Dataset
data = {
    'Study_Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Attendance': [50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
    'Marks': [30, 35, 40, 45, 55, 60, 65, 75, 85, 95]
}

df = pd.DataFrame(data)

print("Student Dataset:")
print(df)

# 2. Univariate Analysis
plt.hist(df['Marks'])
plt.title("Distribution of Marks")
plt.xlabel("Marks")
plt.ylabel("Frequency")
plt.show()

# 3. Bivariate Analysis
plt.scatter(df['Study_Hours'], df['Marks'])
plt.title("Study Hours vs Marks")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.show()

# 4. Multivariate Analysis
sns.heatmap(df.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.show()
