"""
Exercise 1.1: Use of Registers
==============================
This exercise explores how different implementations affect performance
when calculating differences between consecutive elements.

Key concepts:
- Python lists vs NumPy arrays
- Loop overhead vs vectorized operations
- Register reuse through intermediate variables
"""

import numpy as np
import time


def measure_time(func, *args, runs=3):
    """Measure execution time of a function, return average of multiple runs."""
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        result = func(*args)
        end = time.perf_counter()
        times.append(end - start)
    return result, min(times)  # Return min to avoid OS scheduling noise


# ============================================================================
# Implementation 1: Regular for loop with Python lists
# ============================================================================
def diff_list_simple(X):
    """
    Calculate consecutive differences using a simple for loop.
    Y(i) = X(i+1) - X(i)
    
    This is the most straightforward but slowest implementation because:
    - Each list access X[i] requires index lookup
    - No register reuse - X[i+1] is fetched twice (once as X[i+1], once as X[i] in next iteration)
    - Python loop overhead is significant
    """
    N = len(X)
    Y = [0.0] * (N - 1)  # Pre-allocate list
    for i in range(N - 1):
        Y[i] = X[i + 1] - X[i]
    return Y


# ============================================================================
# Implementation 2: For loop with intermediate variables (register reuse)
# ============================================================================
def diff_list_registers(X):
    """
    Calculate consecutive differences with intermediate variables.
    
    This simulates "register reuse" - we store X[i+1] in a variable
    and reuse it as x_now in the next iteration, avoiding redundant lookups.
    
    Improvement: Each element is fetched only once instead of twice.
    """
    N = len(X)
    Y = [0.0] * (N - 1)
    x_now = X[0]  # Store current value
    for i in range(N - 1):
        x_next = X[i + 1]  # Fetch next value once
        Y[i] = x_next - x_now
        x_now = x_next  # Reuse for next iteration
    return Y


# ============================================================================
# Implementation 3: For loop with NumPy arrays (no register reuse)
# ============================================================================
def diff_numpy_simple(X):
    """
    Same as Implementation 1, but using NumPy arrays.
    
    NumPy arrays have better memory locality than Python lists,
    but we still have Python loop overhead.
    """
    N = len(X)
    Y = np.zeros(N - 1)
    for i in range(N - 1):
        Y[i] = X[i + 1] - X[i]
    return Y


# ============================================================================
# Implementation 4: For loop with NumPy arrays and intermediate variables
# ============================================================================
def diff_numpy_registers(X):
    """
    Same as Implementation 2, but using NumPy arrays.
    
    Combines NumPy's memory efficiency with register reuse.
    """
    N = len(X)
    Y = np.zeros(N - 1)
    x_now = X[0]
    for i in range(N - 1):
        x_next = X[i + 1]
        Y[i] = x_next - x_now
        x_now = x_next
    return Y


# ============================================================================
# Implementation 5: NumPy vectorized (numpy.diff)
# ============================================================================
def diff_numpy_vectorized(X):
    """
    Use NumPy's built-in diff function.
    
    This is the fastest implementation because:
    - No Python loop overhead (loop happens in optimized C code)
    - Exploits SIMD (Single Instruction Multiple Data) / wide registers
    - Better cache utilization through sequential memory access
    - NumPy can process multiple elements simultaneously
    """
    return np.diff(X)


# ============================================================================
# Main execution and timing comparison
# ============================================================================
def main():
    # Adjust N based on your computer speed (1e6 to 1e8)
    N = 1_000_000  # Start with 1 million elements
    print(f"Exercise 1.1: Consecutive Differences")
    print(f"=" * 60)
    print(f"Vector size N = {N:,}")
    print()

    # Generate random data
    print("Generating random data...")
    np.random.seed(42)  # For reproducibility
    X_numpy = np.random.rand(N)
    X_list = X_numpy.tolist()
    print(f"Data generated: {N:,} random numbers")
    print()

    # Run all implementations and measure time
    print("Running implementations...")
    print("-" * 60)

    results = {}

    # Implementation 1: List simple
    print("1. Python list - simple loop...", end=" ", flush=True)
    Y1, t1 = measure_time(diff_list_simple, X_list)
    results["List (simple)"] = t1
    print(f"Done: {t1:.4f} seconds")

    # Implementation 2: List with registers
    print("2. Python list - with registers...", end=" ", flush=True)
    Y2, t2 = measure_time(diff_list_registers, X_list)
    results["List (registers)"] = t2
    print(f"Done: {t2:.4f} seconds")

    # Implementation 3: NumPy simple
    print("3. NumPy array - simple loop...", end=" ", flush=True)
    Y3, t3 = measure_time(diff_numpy_simple, X_numpy)
    results["NumPy (simple)"] = t3
    print(f"Done: {t3:.4f} seconds")

    # Implementation 4: NumPy with registers
    print("4. NumPy array - with registers...", end=" ", flush=True)
    Y4, t4 = measure_time(diff_numpy_registers, X_numpy)
    results["NumPy (registers)"] = t4
    print(f"Done: {t4:.4f} seconds")

    # Implementation 5: NumPy vectorized
    print("5. NumPy vectorized (np.diff)...", end=" ", flush=True)
    Y5, t5 = measure_time(diff_numpy_vectorized, X_numpy)
    results["NumPy (vectorized)"] = t5
    print(f"Done: {t5:.4f} seconds")

    # Verify all results are the same (within floating point tolerance)
    print()
    print("Verifying results match...")
    Y1_np = np.array(Y1)
    Y2_np = np.array(Y2)
    assert np.allclose(Y1_np, Y5), "Implementation 1 mismatch!"
    assert np.allclose(Y2_np, Y5), "Implementation 2 mismatch!"
    assert np.allclose(Y3, Y5), "Implementation 3 mismatch!"
    assert np.allclose(Y4, Y5), "Implementation 4 mismatch!"
    print("All implementations produce identical results ✓")

    # Summary table
    print()
    print("=" * 60)
    print("TIMING SUMMARY")
    print("=" * 60)
    print(f"{'Implementation':<25} {'Time (s)':<12} {'Speedup':<10}")
    print("-" * 60)
    
    baseline = results["List (simple)"]
    for name, t in results.items():
        speedup = baseline / t
        print(f"{name:<25} {t:<12.4f} {speedup:<10.1f}x")

    # Performance explanation
    print()
    print("=" * 60)
    print("PERFORMANCE EXPLANATION")
    print("=" * 60)
    print("""
1. Python List (simple) - SLOWEST
   - Each X[i] access requires Python object lookup
   - X[i+1] is accessed, then X[i] is accessed again in next iteration
   - High Python interpreter overhead for each loop iteration

2. Python List (registers) - SLIGHTLY FASTER
   - Reuses X[i+1] from previous iteration, reducing lookups
   - Still has Python loop overhead
   - Improvement depends on how much lookup cost dominates

3. NumPy Array (simple) - SIMILAR TO #1
   - NumPy arrays have better memory layout than lists
   - BUT: Python loop overhead still dominates
   - NumPy indexing in a Python loop doesn't help much

4. NumPy Array (registers) - SIMILAR TO #2
   - Combines NumPy efficiency with register reuse
   - Still limited by Python loop overhead

5. NumPy Vectorized - FASTEST (typically 10-100x faster)
   - No Python loop - computation happens in compiled C code
   - SIMD operations: processes multiple elements per CPU instruction
   - Optimal cache usage: sequential memory access pattern
   - Modern CPUs have 256-bit or 512-bit SIMD registers (AVX/AVX-512)
     that can process 4-8 double-precision numbers simultaneously
""")


if __name__ == "__main__":
    main()
