
import matplotlib.pyplot as plt
import numpy as np

# Sample Data
x = np.array([1, 2, 3, 4, 5])
y = np.array([10, 20, 15, 30, 25])

# 1. Line Plot
plt.figure()
plt.plot(x, y)
plt.title("Line Plot")
plt.xlabel("X Values")
plt.ylabel("Y Values")
plt.show()

# 2. Bar Chart
plt.figure()
plt.bar(x, y)
plt.title("Bar Chart")
plt.xlabel("X Values")
plt.ylabel("Y Values")
plt.show()

# 3. Horizontal Bar Chart
plt.figure()
plt.barh(x, y)
plt.title("Horizontal Bar Chart")
plt.xlabel("Y Values")
plt.ylabel("X Values")
plt.show()

# 4. Scatter Plot
plt.figure()
plt.scatter(x, y)
plt.title("Scatter Plot")
plt.xlabel("X Values")
plt.ylabel("Y Values")
plt.show()

# 5. Pie Chart
labels = ['Python', 'Java', 'C++', 'JavaScript']
sizes = [40, 25, 20, 15]

plt.figure()
plt.pie(sizes, labels=labels, autopct='%1.1f%%')
plt.title("Pie Chart")
plt.show()

# 6. Histogram
data = np.random.normal(50, 10, 100)

plt.figure()
plt.hist(data, bins=10)
plt.title("Histogram")
plt.xlabel("Values")
plt.ylabel("Frequency")
plt.show()

# 7. Subplot
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.plot(x, y)
plt.title("Line Plot")

plt.subplot(1, 2, 2)
plt.bar(x, y)
plt.title("Bar Chart")

plt.tight_layout()
plt.show()

# 8. Multiple Lines
y1 = [10, 20, 15, 30, 25]
y2 = [5, 15, 25, 20, 35]

plt.figure()
plt.plot(x, y1, label='Line 1')
plt.plot(x, y2, label='Line 2')
plt.title("Multiple Line Plot")
plt.xlabel("X Values")
plt.ylabel("Y Values")
plt.legend()
plt.show()

# 9. Grid Function
plt.figure()
plt.plot(x, y)
plt.title("Plot with Grid")
plt.xlabel("X Values")
plt.ylabel("Y Values")
plt.grid(True)
plt.show()

# 10. Save Figure
plt.figure()
plt.plot(x, y)
plt.title("Saved Plot")
plt.savefig("matplotlib_plot.png")
plt.show()

print("All Matplotlib Operations Completed Successfully!")
