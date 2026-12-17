
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# Set Style
sns.set_theme(style="whitegrid")

# Create Dataset
data = pd.DataFrame({
    'Study_Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Marks': [35, 40, 45, 50, 55, 65, 70, 75, 85, 95],
    'Age': [18, 19, 20, 21, 22, 20, 21, 22, 23, 24],
    'Department': ['CSE', 'EEE', 'BBA', 'CSE', 'EEE',
                   'BBA', 'CSE', 'EEE', 'BBA', 'CSE']
})

# 1. Scatter Plot
plt.figure(figsize=(7, 5))
sns.scatterplot(data=data, x='Study_Hours', y='Marks')
plt.title("1. Scatter Plot")
plt.savefig("01_scatter_plot.png")
plt.show()

# 2. Line Plot
plt.figure(figsize=(7, 5))
sns.lineplot(data=data, x='Study_Hours', y='Marks', marker='o')
plt.title("2. Line Plot")
plt.savefig("02_line_plot.png")
plt.show()

# 3. Bar Plot
plt.figure(figsize=(7, 5))
sns.barplot(data=data, x='Department', y='Marks')
plt.title("3. Bar Plot")
plt.savefig("03_bar_plot.png")
plt.show()

# 4. Count Plot
plt.figure(figsize=(7, 5))
sns.countplot(data=data, x='Department')
plt.title("4. Count Plot")
plt.savefig("04_count_plot.png")
plt.show()

# 5. Histogram
plt.figure(figsize=(7, 5))
sns.histplot(data=data, x='Marks', bins=5)
plt.title("5. Histogram")
plt.savefig("05_histogram.png")
plt.show()

# 6. Box Plot
plt.figure(figsize=(7, 5))
sns.boxplot(data=data, x='Department', y='Marks')
plt.title("6. Box Plot")
plt.savefig("06_box_plot.png")
plt.show()

# 7. Violin Plot
plt.figure(figsize=(7, 5))
sns.violinplot(data=data, x='Department', y='Marks')
plt.title("7. Violin Plot")
plt.savefig("07_violin_plot.png")
plt.show()

# 8. Heatmap
plt.figure(figsize=(7, 5))
correlation = data[['Study_Hours', 'Marks', 'Age']].corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm')
plt.title("8. Heatmap")
plt.savefig("08_heatmap.png")
plt.show()

# 9. KDE Plot
plt.figure(figsize=(7, 5))
sns.kdeplot(data=data, x='Marks', fill=True)
plt.title("9. KDE Plot")
plt.savefig("09_kde_plot.png")
plt.show()

# 10. Regression Plot
plt.figure(figsize=(7, 5))
sns.regplot(data=data, x='Study_Hours', y='Marks')
plt.title("10. Regression Plot")
plt.savefig("10_regression_plot.png")
plt.show()

print("All 10 Seaborn Diagrams Completed Successfully!")
