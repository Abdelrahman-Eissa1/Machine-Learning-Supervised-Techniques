# Supervised Machine Learning: Implementations & Analysis

Exercises from my supervised machine learning course in the BSc Artificial Intelligence at JKU Linz. Some algorithms are implemented from scratch in NumPy (logistic regression, Gaussian discriminant analysis, evaluation metrics). Others are analysed with scikit-learn (k-NN, SVMs, decision trees, random forests), with the focus on tuning, evaluation and interpretation.

## 🛠 Modules

### 🧪 [Statistical Foundations: Bivariate Normal Data](./Mathematical-Foundations-AI)
*   Generated 100,000+ samples from a bivariate normal distribution with vectorized NumPy.
*   Visualized the density with alpha blending.

### 🤖 [k-Nearest Neighbors with Cross-Validation](./k-Nearest-Neighbors-Analysis)
*   Wrote the 10-fold cross-validation loop and the zero-one loss myself; the k-NN classifier is scikit-learn's.
*   Tuned $k$ and plotted the error curve to show the bias-variance tradeoff.

### 📈 [Gaussian Discriminant Analysis (from scratch)](./Gaussian-Discriminant-Analysis)
*   Implemented a quadratic Gaussian classifier in NumPy.
*   Estimated class means and covariance matrices with maximum likelihood.
*   Derived and plotted the quadratic decision boundary.

### ⚖️ [Model Evaluation & Bias-Variance](./Model-Evaluation-and-Bias-Variance)
*   Simulated the bias-variance tradeoff with polynomial regression of increasing degree.
*   Implemented precision, recall and F1 from confusion-matrix counts.

### 🛡️ [SVM: Kernel Analysis](./SVM-Kernel-Analysis-Optimization)
*   Trained SVMs with polynomial and RBF kernels (scikit-learn) and plotted decision boundaries and support vectors.
*   Covered the theory in the course exercise: Lagrangian, KKT conditions and the dual problem.

### 🌳 [Decision Trees & Benchmarks](./Decision-Tree-Optimization-Benchmarks)
*   Tuned decision trees (depth, Gini vs. entropy) with randomized search.
*   Compared decision trees, k-NN and SVM on Fashion-MNIST by accuracy and run time.

### 🧩 [Ensemble Learning & Interpretability](./Ensemble-Learning-Interpretability)
*   Theory: AdaBoost as forward stagewise additive modeling with exponential loss.
*   Trained a random forest to tell dresses from bags in Fashion-MNIST and mapped which pixels it relies on.

### 📉 [Logistic Regression (from scratch)](./Logistic-Regression-from-Scratch)
*   Implemented logistic regression in NumPy: binary cross-entropy loss, analytical gradient and gradient descent with a stopping criterion.
*   Evaluated with ROC curves and AUC.

## 📂 Data
The Fashion-MNIST modules download their data automatically. The other modules expect the course's CSV files (`DataSet1.csv`, `normal.csv`, `radial_data.csv`, `DataSet_LR_a.csv`) next to the script; these course files are not included in this repository.

## 🧰 Tech Stack
*   **Language:** Python 3
*   **Libraries:** NumPy, pandas, scikit-learn, Matplotlib, Seaborn (see [`requirements.txt`](requirements.txt))
