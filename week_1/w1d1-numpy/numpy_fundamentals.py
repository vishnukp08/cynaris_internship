import numpy as np

# 1. Create 1D, 2D, and 3D arrays and verify shapes
arr_1d = np.array([10, 20, 30, 40], dtype=np.float64)
arr_2d = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64)
arr_3d = np.zeros((2, 2, 3), dtype=np.float64)

print(f"1D shape: {arr_1d.shape} | ndim: {arr_1d.ndim}")
print(f"2D shape: {arr_2d.shape} | ndim: {arr_2d.ndim}")
print(f"3D shape: {arr_3d.shape} | ndim: {arr_3d.ndim}\n")

# 2. Broadcasting, Vectorised Operations, and Matrix Multiplication
# Ensure bias is 1D and explicitly reshaped for clarity in ML batch feature contexts
bias = np.asarray([10, 20, 30], dtype=np.float64).reshape(1, -1)
assert arr_2d.shape[1] == bias.shape[1], f"Broadcast mismatch: {arr_2d.shape} vs {bias.shape}"
broadcasted = arr_2d + bias
print("Broadcasted (arr_2d + bias):\n", broadcasted)

# Vectorised operation: float64 prevents integer overflow before division
with np.errstate(divide="warn", invalid="warn"):
    vectorised = (arr_1d ** 2) / 100.0
print("\nVectorised result:", vectorised)

# Matrix multiplication: (2, 3) @ (3, 2) -> (2, 2)
weights = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float64)
assert arr_2d.shape[1] == weights.shape[0], f"Shape mismatch: {arr_2d.shape} vs {weights.shape}"
mat_mul = arr_2d @ weights
print("\nMatrix multiplication (arr_2d @ weights):\n", mat_mul)

# 3. Real CSV Dataset Statistics (mean, std, correlation)
csv_path = "data.csv"

try:
    data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
    # Remove any rows containing NaN values
    data = data[~np.isnan(data).any(axis=1)]
except OSError:
    print("\n[Note: data.csv not found, using sample numeric matrix]")
    data = np.array([
        [1.0, 52.0],
        [2.0, 58.0],
        [3.5, 67.0],
        [4.0, 74.0],
        [5.5, 85.0],
        [6.0, 91.0],
    ], dtype=np.float64)

if data.size == 0 or data.ndim != 2:
    raise ValueError("Dataset is empty or not 2D after cleaning NaN values.")

col_means = np.mean(data, axis=0)
col_stds = np.std(data, axis=0)
corr_matrix = np.corrcoef(data, rowvar=False)

print(f"\nMean per column: {col_means}")
print(f"Std dev per column: {col_stds}")
print("Correlation matrix:\n", corr_matrix)
