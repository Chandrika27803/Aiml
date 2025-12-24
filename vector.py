"""
Program 1 – Working With Vectors (Addition, Scalar
Multiplication, Dot Product)
Learning objective: Understand how to represent vectors in Python and perform basic
operations relevant to ML.
In Machine Learning, data points and model parameters are often represented as
vectors. A vector is simply an ordered list of numbers. We use vectors to represent:
- Features of a data point (e.g., height, weight, age)
- Weights in a linear model
This program shows how to:
- Create vectors using NumPy
- Add and subtract vectors
- Multiply a vector by a scalar
- Compute the dot product and interpret it as a measure of similarity.
Step-by-step logic:
1. 1. Import the NumPy library as np.
2. 2. Create two 3-dimensional vectors v1 and v2 using numpy.array.
3. 3. Print the original vectors to understand their values.
4. 4. Compute vector addition v_add = v1 + v2 and print it.
5. 5. Compute vector subtraction v_sub = v1 - v2 and print it.
6. 6. Choose a scalar value alpha (for example, 2.5) and compute alpha * v1.
7. 7. Compute the dot product v1_dot_v2 using np.dot.
8. 8. Compute the magnitudes (lengths) of v1 and v2.
9. 9. Compute the cosine similarity between v1 and v2 using the dot product formula.
10. 10. Print all results with clear labels so that you can understand each operation.
Complete Python program:
"""
#!/usr/bin/env python3
import numpy as np


def main():
    # 1. Create two 3D vectors
    v1 = np.array([1, 2, 3])
    v2 = np.array([4, 5, 6])
    print("Vector v1:", v1)
    print("Vector v2:", v2)
    print("-" * 40)
    # 2. Vector addition and subtraction
    v_add = v1 + v2
    v_sub = v1 - v2
    print("v1 + v2 =", v_add)
    print("v1 - v2 =", v_sub)
    print("-" * 40)
    # 3. Scalar multiplication
    alpha = 2.5
    v_scaled = alpha * v1
    print(f"{alpha} * v1 =", v_scaled)
    print("-" * 40)
    # 4. Dot product
    dot = np.dot(v1, v2)
    print("Dot product v1 · v2 =", dot)
    # 5. Magnitudes (lengths) of vectors
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    print("|v1| =", norm_v1)
    print("|v2| =", norm_v2)
    # 6. Cosine similarity = (v1 · v2) / (|v1| * |v2|)
    cosine_similarity = dot / (norm_v1 * norm_v2)
    print("Cosine similarity between v1 and v2 =", cosine_similarity)
    print("Interpretation:")
    print("- Dot product tells us how aligned the vectors are.")
    print("- Cosine similarity is 1 when vectors point in the same direction,")
    print(" 0 when they are orthogonal (independent), and -1 when opposite.")
if __name__ == "__main__":
    main()

