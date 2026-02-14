"""
Exercise 1.2B: Memory Organization - Practical
===============================================

Comparing row-wise vs column-wise operations on different memory layouts.
This demonstrates how memory access patterns affect performance.
"""

import numpy as np
import time


def measure_time(func, *args, runs=5):
    """Measure execution time of a function."""
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        result = func(*args)
        end = time.perf_counter()
        times.append(end - start)
    return result, min(times)


# ============================================================================
# Row-wise and Column-wise sum functions
# ============================================================================

def sum_over_rows(X):
    """
    Loop over each row and calculate row sum.
    For an NxM matrix, this produces M sums (one per column after summing rows).
    Wait - let me clarify: "loops over each row and calculates the row-sum"
    means for each row, compute the sum of that row's elements.
    Result: N sums (one per row)
    """
    n_rows = X.shape[0]
    result = np.zeros(n_rows)
    for i in range(n_rows):
        result[i] = np.sum(X[i, :])  # Sum all columns in row i
    return result


def sum_over_columns(X):
    """
    Loop over each column and calculate column sum.
    Result: M sums (one per column)
    """
    n_cols = X.shape[1]
    result = np.zeros(n_cols)
    for j in range(n_cols):
        result[j] = np.sum(X[:, j])  # Sum all rows in column j
    return result


# ============================================================================
# Main execution
# ============================================================================

def main():
    print("Exercise 1.2B: Memory Layout Performance Test")
    print("=" * 70)
    
    # Dimensions: N >> M
    N = 100_000  # Number of rows (large)
    M = 100      # Number of columns (small)
    
    print(f"Matrix dimensions: N = {N:,} rows, M = {M:,} columns")
    print()
    
    # Generate random data
    np.random.seed(42)
    
    # X: N x M matrix (tall and narrow)
    # Y: M x N matrix (short and wide)
    
    print("Creating test matrices...")
    print("-" * 70)
    
    # Create arrays with explicit memory layouts
    # C-order (row-major): rows are contiguous in memory
    X_C = np.random.rand(N, M).astype(np.float64, order='C')
    Y_C = np.random.rand(M, N).astype(np.float64, order='C')
    
    # F-order (column-major): columns are contiguous in memory
    X_F = np.asfortranarray(X_C)  # Same data, Fortran layout
    Y_F = np.asfortranarray(Y_C)  # Same data, Fortran layout
    
    print(f"X (NxM = {N}x{M}):")
    print(f"  C-order: contiguous={X_C.flags['C_CONTIGUOUS']}, shape={X_C.shape}")
    print(f"  F-order: contiguous={X_F.flags['F_CONTIGUOUS']}, shape={X_F.shape}")
    print(f"Y (MxN = {M}x{N}):")
    print(f"  C-order: contiguous={Y_C.flags['C_CONTIGUOUS']}, shape={Y_C.shape}")
    print(f"  F-order: contiguous={Y_F.flags['F_CONTIGUOUS']}, shape={Y_F.shape}")
    print()
    
    # ========================================================================
    # Test all combinations
    # ========================================================================
    print("=" * 70)
    print("TIMING RESULTS")
    print("=" * 70)
    print()
    
    results = {}
    
    # Test X matrix (N x M) - tall matrix, many rows, few columns
    print(f"X matrix ({N} x {M}) - many rows, few columns:")
    print("-" * 50)
    
    _, t = measure_time(sum_over_rows, X_C)
    results["X_C row-sum"] = t
    print(f"  C-order, sum over rows:    {t:.6f} s  (N={N} iterations, M={M} elements each)")
    
    _, t = measure_time(sum_over_columns, X_C)
    results["X_C col-sum"] = t
    print(f"  C-order, sum over columns: {t:.6f} s  (M={M} iterations, N={N} elements each)")
    
    _, t = measure_time(sum_over_rows, X_F)
    results["X_F row-sum"] = t
    print(f"  F-order, sum over rows:    {t:.6f} s  (N={N} iterations, M={M} elements each)")
    
    _, t = measure_time(sum_over_columns, X_F)
    results["X_F col-sum"] = t
    print(f"  F-order, sum over columns: {t:.6f} s  (M={M} iterations, N={N} elements each)")
    
    print()
    
    # Test Y matrix (M x N) - wide matrix, few rows, many columns
    print(f"Y matrix ({M} x {N}) - few rows, many columns:")
    print("-" * 50)
    
    _, t = measure_time(sum_over_rows, Y_C)
    results["Y_C row-sum"] = t
    print(f"  C-order, sum over rows:    {t:.6f} s  (M={M} iterations, N={N} elements each)")
    
    _, t = measure_time(sum_over_columns, Y_C)
    results["Y_C col-sum"] = t
    print(f"  C-order, sum over columns: {t:.6f} s  (N={N} iterations, M={M} elements each)")
    
    _, t = measure_time(sum_over_rows, Y_F)
    results["Y_F row-sum"] = t
    print(f"  F-order, sum over rows:    {t:.6f} s  (M={M} iterations, N={N} elements each)")
    
    _, t = measure_time(sum_over_columns, Y_F)
    results["Y_F col-sum"] = t
    print(f"  F-order, sum over columns: {t:.6f} s  (N={N} iterations, M={M} elements each)")
    
    # ========================================================================
    # Analysis
    # ========================================================================
    print()
    print("=" * 70)
    print("ANALYSIS AND EXPLANATION")
    print("=" * 70)
    print("""
EXPECTED BEHAVIOR:

For C-order (row-major) arrays:
  - Row operations are FAST: accessing X[i, :] reads contiguous memory
  - Column operations are SLOW: accessing X[:, j] has stride = row_size

For F-order (column-major) arrays:
  - Column operations are FAST: accessing X[:, j] reads contiguous memory
  - Row operations are SLOW: accessing X[i, :] has stride = column_size

MATCHING EXPECTATIONS:

The results should show:
1. X_C row-sum should be faster than X_C col-sum
2. X_F col-sum should be faster than X_F row-sum
3. Similar patterns for Y matrix

CACHE EFFECTS:

Modern CPUs load data in cache lines (typically 64 bytes = 8 doubles).
When accessing contiguous memory:
  - One cache miss loads multiple useful values
  - Subsequent accesses hit the cache (cache locality)

When accessing with large stride:
  - Each access may cause a cache miss
  - Cache lines contain unused data (cache pollution)
  
For our test with N=100,000 and M=100:
  - Row in C-order: 100 elements = 800 bytes ≈ 12 cache lines
  - Column in C-order: 100,000 elements with stride 800 bytes = terrible locality!

WHY PYTHON LISTS DON'T SHOW THIS DIFFERENCE:

Python 2D lists are NOT contiguous in memory:
  - A 2D list is a list of lists (list of pointers)
  - Each row can be anywhere in memory
  - Accessing row[i] or iterating columns both require pointer chasing
  - No cache locality advantage either way
  - The overhead of Python object access dominates any memory layout effects
""")
    
    # ========================================================================
    # Demonstrate with 2D Python list (for comparison)
    # ========================================================================
    print()
    print("=" * 70)
    print("BONUS: 2D Python List Comparison")
    print("=" * 70)
    
    # Create smaller test for lists (they're slow)
    N_small = 10_000
    M_small = 100
    print(f"Using smaller dimensions for lists: {N_small} x {M_small}")
    
    # Create 2D list
    list_2d = [[float(i * M_small + j) for j in range(M_small)] for i in range(N_small)]
    
    def sum_rows_list(L):
        """Sum over rows for 2D list."""
        return [sum(row) for row in L]
    
    def sum_cols_list(L):
        """Sum over columns for 2D list."""
        n_cols = len(L[0])
        return [sum(row[j] for row in L) for j in range(n_cols)]
    
    _, t_row = measure_time(sum_rows_list, list_2d)
    _, t_col = measure_time(sum_cols_list, list_2d)
    
    print(f"2D Python list ({N_small} x {M_small}):")
    print(f"  Sum over rows:    {t_row:.6f} s")
    print(f"  Sum over columns: {t_col:.6f} s")
    print(f"  Ratio (col/row):  {t_col/t_row:.2f}x")
    print()
    print("""
Note: The ratio for Python lists is often close to 1 or may even favor
columns slightly due to Python's internal optimizations. The key point
is that there's no dramatic 10-100x difference like with NumPy arrays
because Python lists don't have memory locality to begin with.
""")


if __name__ == "__main__":
    main()
