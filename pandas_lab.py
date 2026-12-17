
import pandas as pd

# Creating a DataFrame
data = {
    'Name': ['Siam', 'Masum', 'Sorob', 'Ajanta', 'Sagor'],
    'Age': [22, 23, 21, 22, 24],
    'Department': ['CSE', 'EEE', 'CSE', 'BBA', 'CSE'],
    'Marks': [85, 78, 92, 88, 75]
}

df = pd.DataFrame(data)

# 1. Display the DataFrame
print("Original DataFrame:")
print(df)

# 2. Display first two rows
print("\nFirst Two Rows:")
print(df.head(2))

# 3. Display last two rows
print("\nLast Two Rows:")
print(df.tail(2))

# 4. Display DataFrame information
print("\nDataFrame Information:")
df.info()

# 5. Display statistical summary
print("\nStatistical Summary:")
print(df.describe())

# 6. Display column names
print("\nColumn Names:")
print(df.columns)

# 7. Display shape of DataFrame
print("\nDataFrame Shape:")
print(df.shape)

# 8. Select a single column
print("\nName Column:")
print(df['Name'])

# 9. Select multiple columns
print("\nName and Marks:")
print(df[['Name', 'Marks']])

# 10. Filter rows based on condition
print("\nStudents with Marks greater than 80:")
print(df[df['Marks'] > 80])

# 11. Sort DataFrame by Marks
print("\nSorted by Marks:")
print(df.sort_values(by='Marks'))

# 12. Calculate average marks
print("\nAverage Marks:")
print(df['Marks'].mean())

# 13. Calculate maximum marks
print("\nMaximum Marks:")
print(df['Marks'].max())

# 14. Calculate minimum marks
print("\nMinimum Marks:")
print(df['Marks'].min())

# 15. Count values in Department
print("\nDepartment Count:")
print(df['Department'].value_counts())

# 16. Add a new column
df['Result'] = ['Pass', 'Pass', 'Pass', 'Pass', 'Pass']
print("\nAfter Adding New Column:")
print(df)

# 17. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 18. Group data by Department
print("\nAverage Marks by Department:")
print(df.groupby('Department')['Marks'].mean())

# 19. Drop a column
df = df.drop(columns=['Result'])
print("\nAfter Dropping Result Column:")
print(df)

# 20. Display DataFrame using loc
print("\nFirst Row Using loc:")
print(df.loc[0])

print("\nAll Operations Completed Successfully!")
