# Python Performance Optimization Exercises

A collection of exercises exploring Python performance optimization techniques, memory layouts, and numerical computing with NumPy.

## 📋 Overview

These exercises demonstrate key concepts in high-performance Python programming:

1. **Register Usage & Vectorization** - Understanding why vectorized operations are faster
2. **Memory Organization** - C vs Fortran memory layouts and their performance implications
3. **Mandelbrot Set** - Practical application comparing naive vs vectorized algorithms

## 🛠️ Requirements

- Python 3.10+
- NumPy
- Matplotlib (for visualization)

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/AmirDanesh/python-performance-exercises.git
cd python-performance-exercises

# Create virtual environment (optional but recommended)
python -m venv .venv

# Activate virtual environment
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# Install dependencies
pip install numpy matplotlib
```

## 🚀 Running the Exercises

### Exercise 1.1: Use of Registers

Compares different implementations for calculating consecutive differences between array elements.

```bash
python exercise_1_1_registers.py
```

**What it demonstrates:**
- Python list vs NumPy array performance
- Effect of intermediate variables ("register reuse")
- Power of NumPy vectorization (`np.diff`)

**Key findings:**
- Vectorized NumPy is typically **30-100x faster** than Python loops
- Using intermediate variables provides modest improvement in loops
- NumPy arrays with Python loops can be *slower* than pure Python lists

---

### Exercise 1.2A: Memory Organization (Theory)

Explains the difference between C-style (row-major) and Fortran-style (column-major) memory layouts.

```bash
python exercise_1_2a_theory.py
```

**What it demonstrates:**
- How the same data appears differently based on memory layout
- Given `[1, 2, 3, 4, 5, 6]` in memory:
  - **F2x3** (Fortran 2×3): `[[1,3,5], [2,4,6]]`
  - **C2x3** (C-style 2×3): `[[1,2,3], [4,5,6]]`
- Transpose relationships: `F2x3 == C3x2.T`

---

### Exercise 1.2B: Memory Organization (Practical)

Measures performance differences between row-wise and column-wise operations on different memory layouts.

```bash
python exercise_1_2b_practical.py
```

**What it demonstrates:**
- C-order arrays: row operations are fast (contiguous memory)
- F-order arrays: column operations are fast (contiguous memory)
- Python 2D lists don't show this effect (no memory locality)

**Key insight:** Always access arrays in their natural order for best cache performance!

---

### Mini-Project: Mandelbrot Set

Computes and visualizes the famous Mandelbrot fractal using both naive and vectorized approaches.

```bash
python mandelbrot.py
```

**What it demonstrates:**
- Naive algorithm with nested for-loops
- NumPy vectorized algorithm processing all pixels simultaneously
- Performance comparison (vectorized is **5-10x faster**)

**Output:**
- Saves `mandelbrot.png` (if display available) or `mandelbrot_data.npy`

## 📊 Sample Output

### Exercise 1.1 Results
```
Implementation            Time (s)     Speedup
------------------------------------------------------------
List (simple)             0.0874       1.0x
List (registers)          0.0876       1.0x
NumPy (simple)            0.3086       0.3x
NumPy (registers)         0.2257       0.4x
NumPy (vectorized)        0.0026       34.0x
```

### Exercise 1.2B Results
```
X matrix (100000 x 100):
  C-order, sum over rows:    0.362 s
  C-order, sum over columns: 0.082 s
  F-order, sum over columns: 0.012 s  ← Fastest!
```

## 📚 Concepts Covered

| Concept | Exercise | Description |
|---------|----------|-------------|
| Vectorization | 1.1, Mandelbrot | Using NumPy operations instead of Python loops |
| SIMD | 1.1 | Single Instruction Multiple Data (wide registers) |
| Cache Locality | 1.2B | Accessing contiguous memory for better performance |
| Memory Layout | 1.2A, 1.2B | Row-major (C) vs Column-major (Fortran) |
| Complex Iteration | Mandelbrot | z = z² + c iteration for fractal generation |

## 🎯 Key Takeaways

1. **Always prefer NumPy vectorized operations** over Python loops for numerical work
2. **Memory layout matters** - access arrays in their natural order
3. **Python loop overhead dominates** - even with NumPy arrays, Python loops are slow
4. **Cache efficiency** - contiguous memory access can be 10-30x faster

## 📁 File Structure

```
python-performance-exercises/
├── README.md
├── exercise_1_1_registers.py    # Consecutive differences benchmark
├── exercise_1_2a_theory.py      # Memory layout theory
├── exercise_1_2b_practical.py   # Memory layout performance test
└── mandelbrot.py                # Mandelbrot set computation
```

## 📄 License

MIT License - feel free to use for learning and teaching!

## 👤 Author

Created as part of a performance optimization course exercise.
