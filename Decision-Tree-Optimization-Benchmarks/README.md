# Decision Tree Optimization & Classification Benchmarks

This module tunes decision trees with scikit-learn and compares them against k-NN and SVM models on the **Fashion MNIST** dataset.

## 🛠 What it does
- **Hyperparameter Tuning:** `RandomizedSearchCV` over tree depth and splitting criterion (Gini vs. entropy).
- **Cross-Algorithm Benchmarking:** Evaluating Decision Trees, k-Nearest Neighbors, and Support Vector Machines on high-dimensional image data.

## 📈 Performance Comparison
The models were evaluated based on **Accuracy** and **run time**. 

### Benchmark Highlights:
*   **Decision Trees:** Provided the fastest training times but were susceptible to variance.
*   **SVM (Poly Kernel):** Achieved high accuracy on image patterns but required significantly more computational resources.
*   **k-NN:** Demonstrated robust baseline performance with no explicit training phase.

![Benchmark Plot](benchmark_comparison.png)

## Dataset
This project utilizes the **Fashion MNIST** dataset (70,000 grayscale images of 10 clothing categories), serving as a complex alternative to the classic MNIST digits.
