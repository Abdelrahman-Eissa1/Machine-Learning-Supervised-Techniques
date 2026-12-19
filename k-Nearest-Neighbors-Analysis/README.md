# k-Nearest Neighbors (k-NN) Performance Analysis

This project explores the behavior of the k-NN algorithm, focusing on hyperparameter tuning and the impact of feature noise on model performance.

## 🚀 What it does
- **Cross-Validation:** My own 10-fold cross-validation loop and zero-one loss around scikit-learn's k-NN classifier.
- **Complexity Analysis:** Visualizing the bias-variance tradeoff by observing how changing `k` impacts the Mean Zero-One Loss.

## 📊 Findings
- **Optimal k:** By inspecting the error plot, we can identify the value of $k$ that minimizes loss before underfitting occurs.

## Visualization Output
![k-NN Error Plot](knn_error_plot.png)

## How to use
Run the analysis script:
```bash
python knn_classification.py
