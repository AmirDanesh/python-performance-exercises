"""
Exercise 1.2A: Memory Organization - C vs Fortran Layout (Theoretical)
======================================================================

Understanding how memory layout affects array access patterns.

Given: 6 elements stored contiguously in memory: 1, 2, 3, 4, 5, 6
"""

import numpy as np

print("Exercise 1.2A: Memory Layout - Theoretical")
print("=" * 70)
print()
print("Given: 6 elements stored contiguously in memory: [1, 2, 3, 4, 5, 6]")
print()

# ============================================================================
# BACKGROUND: Column-Major (Fortran) vs Row-Major (C) Storage
# ============================================================================
print("BACKGROUND: Memory Layout Concepts")
print("-" * 70)
print("""
Column-Major (Fortran style, 'F'):
  - Elements are stored column by column
  - Moving down a column = moving to adjacent memory location
  - First index varies fastest in memory
  
Row-Major (C style, 'C'):
  - Elements are stored row by row  
  - Moving across a row = moving to adjacent memory location
  - Last index varies fastest in memory

Python/NumPy default is Row-Major (C style)
MATLAB/Fortran default is Column-Major (Fortran style)
""")

# ============================================================================
# The Answers
# ============================================================================
print("=" * 70)
print("ANSWERS TO THEORETICAL QUESTIONS")
print("=" * 70)

# Data in memory order
data = np.array([1, 2, 3, 4, 5, 6])

# F2x3: 2x3 matrix, Column-Major (Fortran style)
print()
print("1. F2x3: 2x3 matrix, Column-Major (Fortran style)")
print("-" * 40)
print("""
In column-major order, we fill column by column:
Memory: [1, 2, 3, 4, 5, 6]
         ↓  ↓  ↓  ↓  ↓  ↓
         C1 C1 C2 C2 C3 C3
         R1 R2 R1 R2 R1 R2

Matrix layout (2 rows × 3 columns):
     Col1  Col2  Col3
Row1:  1     3     5
Row2:  2     4     6
""")
F2x3 = data.reshape(2, 3, order='F')
print(f"NumPy verification: F2x3 = data.reshape(2, 3, order='F')")
print(F2x3)

# F3x2: 3x2 matrix, Column-Major (Fortran style)
print()
print("2. F3x2: 3x2 matrix, Column-Major (Fortran style)")
print("-" * 40)
print("""
Memory: [1, 2, 3, 4, 5, 6]
         ↓  ↓  ↓  ↓  ↓  ↓
         C1 C1 C1 C2 C2 C2
         R1 R2 R3 R1 R2 R3

Matrix layout (3 rows × 2 columns):
     Col1  Col2
Row1:  1     4
Row2:  2     5
Row3:  3     6
""")
F3x2 = data.reshape(3, 2, order='F')
print(f"NumPy verification: F3x2 = data.reshape(3, 2, order='F')")
print(F3x2)

# C2x3: 2x3 matrix, Row-Major (C style)
print()
print("3. C2x3: 2x3 matrix, Row-Major (C style)")
print("-" * 40)
print("""
In row-major order, we fill row by row:
Memory: [1, 2, 3, 4, 5, 6]
         ↓  ↓  ↓  ↓  ↓  ↓
         R1 R1 R1 R2 R2 R2
         C1 C2 C3 C1 C2 C3

Matrix layout (2 rows × 3 columns):
     Col1  Col2  Col3
Row1:  1     2     3
Row2:  4     5     6
""")
C2x3 = data.reshape(2, 3, order='C')
print(f"NumPy verification: C2x3 = data.reshape(2, 3, order='C')")
print(C2x3)

# C3x2: 3x2 matrix, Row-Major (C style)
print()
print("4. C3x2: 3x2 matrix, Row-Major (C style)")
print("-" * 40)
print("""
Memory: [1, 2, 3, 4, 5, 6]
         ↓  ↓  ↓  ↓  ↓  ↓
         R1 R1 R2 R2 R3 R3
         C1 C2 C1 C2 C1 C2

Matrix layout (3 rows × 2 columns):
     Col1  Col2
Row1:  1     2
Row2:  3     4
Row3:  5     6
""")
C3x2 = data.reshape(3, 2, order='C')
print(f"NumPy verification: C3x2 = data.reshape(3, 2, order='C')")
print(C3x2)

# ============================================================================
# Relations and Utilization
# ============================================================================
print()
print("=" * 70)
print("RELATIONS BETWEEN THE MATRICES")
print("=" * 70)
print("""
Key Observations:

1. F2x3 and C3x2 are TRANSPOSES of each other:
   - F2x3 = C3x2.T (and vice versa)
   - This is because reading a 2x3 column-major is the same as
     reading a 3x2 row-major and transposing

2. F3x2 and C2x3 are TRANSPOSES of each other:
   - F3x2 = C2x3.T (and vice versa)

3. Same-layout matrices with swapped dimensions are transposes:
   - F2x3.T gives a 3x2 matrix that equals C3x2
   - C2x3.T gives a 3x2 matrix that equals F3x2

HOW TO UTILIZE THIS:

1. Interface between C and Fortran code:
   - When passing arrays between C and Fortran, you can transpose
     instead of converting memory layout (which requires copying)
   
2. Performance optimization:
   - Access patterns should match memory layout
   - In C/Python: iterate over rows (inner loop over columns)
   - In Fortran/MATLAB: iterate over columns (inner loop over rows)
   
3. Zero-copy operations:
   - Changing the interpretation (C ↔ F) is equivalent to transposing
   - NumPy's .T on a contiguous array is very cheap (no copy)
   
4. Interoperability:
   - When reading binary data from Fortran into Python:
     arr.reshape(..., order='F') or use np.asfortranarray()
""")

# Verify the transpose relationships
print()
print("Verification of transpose relationships:")
print("-" * 40)
print(f"F2x3 == C3x2.T: {np.array_equal(F2x3, C3x2.T)}")
print(f"F3x2 == C2x3.T: {np.array_equal(F3x2, C2x3.T)}")
print(f"C2x3 == F3x2.T: {np.array_equal(C2x3, F3x2.T)}")
print(f"C3x2 == F2x3.T: {np.array_equal(C3x2, F2x3.T)}")

# Visual memory layout
print()
print("=" * 70)
print("VISUAL: How arrays are stored in memory")
print("=" * 70)
print("""
Memory Address:    0    1    2    3    4    5
                  ┌────┬────┬────┬────┬────┬────┐
Raw data:         │  1 │  2 │  3 │  4 │  5 │  6 │
                  └────┴────┴────┴────┴────┴────┘

F2x3 (Fortran, 2×3):        C2x3 (C, 2×3):
Reads as:                   Reads as:
    Col 1  2  3                 Col 1  2  3
Row 1 [1   3   5]           Row 1 [1   2   3]
Row 2 [2   4   6]           Row 2 [4   5   6]
(columns consecutive)       (rows consecutive)

F3x2 (Fortran, 3×2):        C3x2 (C, 3×2):
Reads as:                   Reads as:
    Col 1  2                    Col 1  2
Row 1 [1   4]               Row 1 [1   2]
Row 2 [2   5]               Row 2 [3   4]
Row 3 [3   6]               Row 3 [5   6]
""")
