"""
Mini-Project: Computing the Mandelbrot Set
==========================================

The Mandelbrot set is a famous fractal defined by the iteration:
    z_{n+1} = z_n^2 + c

where c is a complex number and z_0 = 0.

A point c is in the Mandelbrot set if the iteration does NOT diverge to infinity.
In practice, we check if |z| > 2 (escape condition) within a maximum number of iterations.

This module implements:
1. Naive algorithm using for-loops (no vectorization)
2. NumPy vectorized algorithm
"""

import numpy as np
import time
import matplotlib.pyplot as plt


# ============================================================================
# Mathematical Background
# ============================================================================
"""
THE MANDELBROT SET ALGORITHM

For each point c in the complex plane:
1. Start with z = 0
2. Iterate: z = z² + c
3. Count iterations until |z| > 2 (escaped) or max_iter reached
4. Points that never escape are in the Mandelbrot set
5. The iteration count determines the color for visualization

Key insight: If |z| > 2, the sequence will definitely diverge to infinity.

Complex number representation:
- c = x + iy where x is real part, y is imaginary part
- z² = (a + bi)² = a² - b² + 2abi
- |z| = sqrt(a² + b²)
"""


# ============================================================================
# Implementation 1: Naive Algorithm (for-loops)
# ============================================================================

def mandelbrot_naive(xmin, xmax, ymin, ymax, width, height, max_iter):
    """
    Compute Mandelbrot set using nested for-loops.
    
    Parameters:
    -----------
    xmin, xmax : float
        Real axis bounds
    ymin, ymax : float
        Imaginary axis bounds  
    width, height : int
        Image dimensions in pixels
    max_iter : int
        Maximum iterations before assuming point is in the set
        
    Returns:
    --------
    result : 2D array
        Iteration counts for each pixel (0 to max_iter)
    """
    # Create result array (using list of lists for pure Python approach)
    result = [[0 for _ in range(width)] for _ in range(height)]
    
    # Calculate step sizes
    dx = (xmax - xmin) / width
    dy = (ymax - ymin) / height
    
    # Iterate over each pixel
    for row in range(height):
        # Imaginary part of c (y-coordinate)
        cy = ymin + row * dy
        
        for col in range(width):
            # Real part of c (x-coordinate)
            cx = xmin + col * dx
            
            # Initialize z = 0
            zx = 0.0
            zy = 0.0
            
            # Iterate until escape or max_iter
            iteration = 0
            while iteration < max_iter:
                # Check escape condition: |z|² > 4 (equivalent to |z| > 2)
                zx2 = zx * zx
                zy2 = zy * zy
                if zx2 + zy2 > 4.0:
                    break
                
                # Compute z = z² + c
                # z² = (zx + zy*i)² = zx² - zy² + 2*zx*zy*i
                zy = 2.0 * zx * zy + cy
                zx = zx2 - zy2 + cx
                
                iteration += 1
            
            result[row][col] = iteration
    
    return result


def mandelbrot_naive_numpy_storage(xmin, xmax, ymin, ymax, width, height, max_iter):
    """
    Same as naive algorithm but stores result in NumPy array.
    Still uses for-loops, no vectorization.
    """
    result = np.zeros((height, width), dtype=np.int32)
    
    dx = (xmax - xmin) / width
    dy = (ymax - ymin) / height
    
    for row in range(height):
        cy = ymin + row * dy
        
        for col in range(width):
            cx = xmin + col * dx
            
            zx = 0.0
            zy = 0.0
            
            iteration = 0
            while iteration < max_iter:
                zx2 = zx * zx
                zy2 = zy * zy
                if zx2 + zy2 > 4.0:
                    break
                
                zy = 2.0 * zx * zy + cy
                zx = zx2 - zy2 + cx
                iteration += 1
            
            result[row, col] = iteration
    
    return result


# ============================================================================
# Implementation 2: NumPy Vectorized Algorithm
# ============================================================================

def mandelbrot_vectorized(xmin, xmax, ymin, ymax, width, height, max_iter):
    """
    Compute Mandelbrot set using NumPy vectorized operations.
    
    Key idea: Instead of iterating pixel by pixel, we:
    1. Create arrays for ALL pixels at once
    2. Apply the iteration formula to ALL pixels simultaneously
    3. Track which pixels have escaped
    
    This leverages:
    - SIMD operations (process multiple values per CPU instruction)
    - Better cache utilization
    - Compiled NumPy routines instead of Python interpreter
    """
    # Create coordinate grids for all pixels at once
    x = np.linspace(xmin, xmax, width)
    y = np.linspace(ymin, ymax, height)
    
    # Create 2D grids using meshgrid
    # X[i,j] = x-coordinate of pixel (i,j)
    # Y[i,j] = y-coordinate of pixel (i,j)
    X, Y = np.meshgrid(x, y)
    
    # Create complex array C where C[i,j] = x + iy for pixel (i,j)
    C = X + 1j * Y
    
    # Initialize Z = 0 for all pixels
    Z = np.zeros_like(C)
    
    # Track iteration count for each pixel
    result = np.zeros(C.shape, dtype=np.int32)
    
    # Track which pixels have NOT escaped yet
    mask = np.ones(C.shape, dtype=bool)
    
    # Iterate
    for iteration in range(max_iter):
        # Apply z = z² + c only to pixels that haven't escaped
        Z[mask] = Z[mask] ** 2 + C[mask]
        
        # Check for escape: |z| > 2 (equivalent to |z|² > 4)
        escaped = mask & (np.abs(Z) > 2)
        
        # Record iteration count for newly escaped pixels
        result[escaped] = iteration + 1
        
        # Update mask: remove escaped pixels
        mask = mask & ~escaped
        
        # Early termination if all pixels have escaped
        if not mask.any():
            break
    
    # Pixels that never escaped get max_iter
    result[mask] = max_iter
    
    return result


def mandelbrot_vectorized_optimized(xmin, xmax, ymin, ymax, width, height, max_iter):
    """
    Optimized vectorized version that avoids some overhead.
    
    Optimizations:
    - Use |z|² instead of |z| to avoid sqrt
    - Process all pixels each iteration (simpler but wastes some computation)
    - This version is often faster for moderate max_iter due to simpler logic
    """
    # Create coordinate arrays
    x = np.linspace(xmin, xmax, width)
    y = np.linspace(ymin, ymax, height)
    X, Y = np.meshgrid(x, y)
    C = X + 1j * Y
    
    # Initialize
    Z = np.zeros_like(C)
    result = np.zeros(C.shape, dtype=np.int32)
    
    for iteration in range(max_iter):
        # Compute z = z² + c for ALL pixels
        Z = Z ** 2 + C
        
        # Find pixels that just escaped (weren't escaped before, are now)
        # |z|² > 4 and result still 0
        escaped = (np.abs(Z) > 2) & (result == 0)
        result[escaped] = iteration + 1
    
    # result = 0 means never escaped (in the set) - we leave as 0 or set to max_iter
    # For visualization, 0 often represents the set itself
    
    return result


# ============================================================================
# Visualization
# ============================================================================

def plot_mandelbrot(result, title="Mandelbrot Set", cmap='hot'):
    """Display the Mandelbrot set."""
    plt.figure(figsize=(12, 9))
    plt.imshow(result, cmap=cmap, extent=[-2.5, 1, -1.25, 1.25])
    plt.colorbar(label='Iterations to escape')
    plt.xlabel('Real(c)')
    plt.ylabel('Imag(c)')
    plt.title(title)
    plt.tight_layout()
    plt.savefig('mandelbrot.png', dpi=150)
    plt.show()


# ============================================================================
# Main execution and timing comparison
# ============================================================================

def main():
    print("Mini-Project: Mandelbrot Set Computation")
    print("=" * 70)
    print()
    
    # Parameters
    # Classic Mandelbrot view: x ∈ [-2.5, 1], y ∈ [-1.25, 1.25]
    xmin, xmax = -2.5, 1.0
    ymin, ymax = -1.25, 1.25
    
    # Image size - adjust based on your computer speed
    # For timing comparison, use smaller sizes first
    width_small, height_small = 200, 150  # For naive algorithm
    width_large, height_large = 800, 600  # For vectorized algorithm
    
    max_iter = 100
    
    print(f"Parameters:")
    print(f"  View: x ∈ [{xmin}, {xmax}], y ∈ [{ymin}, {ymax}]")
    print(f"  Max iterations: {max_iter}")
    print()
    
    # ========================================================================
    # Test naive implementations (smaller size due to speed)
    # ========================================================================
    print(f"Testing NAIVE implementations ({width_small}x{height_small} = {width_small*height_small:,} pixels)")
    print("-" * 70)
    
    # Naive with Python lists
    print("1. Naive (Python lists)...", end=" ", flush=True)
    start = time.perf_counter()
    result1 = mandelbrot_naive(xmin, xmax, ymin, ymax, width_small, height_small, max_iter)
    t1 = time.perf_counter() - start
    print(f"Done: {t1:.3f} seconds")
    
    # Naive with NumPy storage
    print("2. Naive (NumPy storage)...", end=" ", flush=True)
    start = time.perf_counter()
    result2 = mandelbrot_naive_numpy_storage(xmin, xmax, ymin, ymax, width_small, height_small, max_iter)
    t2 = time.perf_counter() - start
    print(f"Done: {t2:.3f} seconds")
    
    # Vectorized on small size for comparison
    print("3. Vectorized (small)...", end=" ", flush=True)
    start = time.perf_counter()
    result3 = mandelbrot_vectorized(xmin, xmax, ymin, ymax, width_small, height_small, max_iter)
    t3 = time.perf_counter() - start
    print(f"Done: {t3:.3f} seconds")
    
    print()
    print(f"Speedup of vectorized over naive (Python lists): {t1/t3:.1f}x")
    print(f"Speedup of vectorized over naive (NumPy storage): {t2/t3:.1f}x")
    
    # ========================================================================
    # Test vectorized on larger size
    # ========================================================================
    print()
    print(f"Testing VECTORIZED implementations ({width_large}x{height_large} = {width_large*height_large:,} pixels)")
    print("-" * 70)
    
    print("4. Vectorized (with mask)...", end=" ", flush=True)
    start = time.perf_counter()
    result4 = mandelbrot_vectorized(xmin, xmax, ymin, ymax, width_large, height_large, max_iter)
    t4 = time.perf_counter() - start
    print(f"Done: {t4:.3f} seconds")
    
    print("5. Vectorized (optimized)...", end=" ", flush=True)
    start = time.perf_counter()
    result5 = mandelbrot_vectorized_optimized(xmin, xmax, ymin, ymax, width_large, height_large, max_iter)
    t5 = time.perf_counter() - start
    print(f"Done: {t5:.3f} seconds")
    
    # ========================================================================
    # Performance scaling estimate
    # ========================================================================
    print()
    print("=" * 70)
    print("PERFORMANCE SCALING ESTIMATE")
    print("=" * 70)
    
    pixels_small = width_small * height_small
    pixels_large = width_large * height_large
    
    # Estimate time for naive on large size
    t1_estimated_large = t1 * (pixels_large / pixels_small)
    
    print(f"Small image:  {width_small}x{height_small} = {pixels_small:,} pixels")
    print(f"Large image:  {width_large}x{height_large} = {pixels_large:,} pixels")
    print(f"Scale factor: {pixels_large/pixels_small:.1f}x")
    print()
    print(f"Naive (Python lists) on small:       {t1:.3f} s")
    print(f"Naive (Python lists) large estimate: {t1_estimated_large:.1f} s")
    print(f"Vectorized on large:                 {t4:.3f} s")
    print(f"Estimated overall speedup:           {t1_estimated_large/t4:.0f}x")
    
    # ========================================================================
    # Summary
    # ========================================================================
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
Key observations:

1. NAIVE ALGORITHM (for-loops):
   - Easy to understand, directly translates the mathematical formula
   - Very slow due to Python interpreter overhead
   - Each pixel is computed independently (embarrassingly parallel)
   - Python lists vs NumPy storage makes little difference (loop dominates)

2. VECTORIZED ALGORITHM (NumPy):
   - Harder to conceptualize but much faster
   - Operates on entire arrays at once
   - Benefits from:
     * Compiled C code in NumPy
     * SIMD instructions (SSE, AVX)
     * Better cache utilization
   - Speedup typically 50-200x over naive implementation

3. FURTHER OPTIMIZATIONS (not implemented here):
   - Numba JIT compilation: can make for-loops nearly as fast as C
   - GPU acceleration (CUDA/OpenCL): massive parallelism
   - Multiprocessing: divide image into chunks for parallel computation
   - Escape-time optimization: stop computing escaped pixels earlier
""")
    
    # ========================================================================
    # Visualization
    # ========================================================================
    print()
    print("Generating visualization...")
    try:
        plot_mandelbrot(result4, f"Mandelbrot Set ({width_large}x{height_large}, max_iter={max_iter})")
        print("Image saved as 'mandelbrot.png'")
    except Exception as e:
        print(f"Could not display plot (maybe no display?): {e}")
        print("Saving result to 'mandelbrot_data.npy' instead...")
        np.save('mandelbrot_data.npy', result4)


if __name__ == "__main__":
    main()
