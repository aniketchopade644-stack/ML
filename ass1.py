import pandas as pd
# Create a dataset
data = {
'Name': ['Amit', 'Rahul', 'Priya', 'Sneha', 'Rohan'],
'Maths': [85, 90, 78, 92, 88],
'Science': [80, 85, 82, 95, 89],
'English': [75, 88, 80, 90, 85]
}
df = pd.DataFrame(data)
df.to_csv('student_marks.csv', index=False)

df = pd.read_csv('student_marks.csv')

print("Student Marks Dataset:")
print(df)