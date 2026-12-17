
import numpy as np

# 1. Creating an Array
arr = np.array([10, 20, 30, 40, 50])
print("Original Array:")
print(arr)

# 2. Creating a 2D Array
arr2 = np.array([[1, 2, 3], [4, 5, 6]])
print("\n2D Array:")
print(arr2)

# 3. Array Dimensions
print("\nNumber of Dimensions:")
print(arr2.ndim)

# 4. Array Shape
print("\nArray Shape:")
print(arr2.shape)

# 5. Array Size
print("\nArray Size:")
print(arr2.size)

# 6. Array Data Type
print("\nArray Data Type:")
print(arr.dtype)

# 7. Array of Zeros
print("\nArray of Zeros:")
print(np.zeros((2, 3)))

# 8. Array of Ones
print("\nArray of Ones:")
print(np.ones((2, 3)))

# 9. Arrange Function
print("\nArrange Function:")
print(np.arange(1, 11))

# 10. Linspace Function
print("\nLinspace Function:")
print(np.linspace(1, 10, 5))

# 11. Reshape Function
print("\nReshape Function:")
print(np.arange(1, 7).reshape(2, 3))

# 12. Array Addition
a = np.array([10, 20, 30])
b = np.array([1, 2, 3])

print("\nArray Addition:")
print(a + b)

# 13. Array Subtraction
print("\nArray Subtraction:")
print(a - b)

# 14. Array Multiplication
print("\nArray Multiplication:")
print(a * b)

# 15. Array Division
print("\nArray Division:")
print(a / b)

# 16. Sum of Array
print("\nSum of Array:")
print(np.sum(arr))

# 17. Mean of Array
print("\nMean of Array:")
print(np.mean(arr))

# 18. Maximum and Minimum
print("\nMaximum Value:")
print(np.max(arr))

print("\nMinimum Value:")
print(np.min(arr))

# 19. Sorting Array
unsorted = np.array([50, 10, 40, 20, 30])
print("\nSorted Array:")
print(np.sort(unsorted))

# 20. Square Root
print("\nSquare Root:")
print(np.sqrt(arr))

# 21. Standard Deviation
print("\nStandard Deviation:")
print(np.std(arr))

# 22. Matrix Transpose
print("\nMatrix Transpose:")
print(arr2.T)

# 23. Matrix Multiplication
m1 = np.array([[1, 2], [3, 4]])
m2 = np.array([[5, 6], [7, 8]])

print("\nMatrix Multiplication:")
print(np.dot(m1, m2))

# 24. Find Unique Values
values = np.array([1, 2, 2, 3, 3, 4, 5])
print("\nUnique Values:")
print(np.unique(values))

# 25. Random Number Generation
print("\nRandom Numbers:")
print(np.random.randint(1, 100, 5))

print("\nAll NumPy Operations Completed Successfully!")
