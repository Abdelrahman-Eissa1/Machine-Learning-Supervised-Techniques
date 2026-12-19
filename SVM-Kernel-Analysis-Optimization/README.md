# SVM: Kernel Analysis & Constrained Optimization

This project trains Support Vector Machines (scikit-learn) with different kernels. The course exercise also covered the theory: moving from the primal problem to the dual form with KKT conditions.

## 🧠 Theory covered in the exercise
- **Constrained Optimization:** Utilizing the Lagrangian and Karush-Kuhn-Tucker (KKT) conditions to solve for optimal hyperplanes.
- **Dual Problem Formulation:** Deriving the dual function to enable the "Kernel Trick" for non-linearly separable data.
- **Kernel Comparison:** Evaluating Polynomial vs. Radial Basis Function (RBF) kernels.

## 🛠 Key Features
- **Kernels:** Polynomial (degree 3) and RBF ($\gamma = 0.5$) kernels with $C = 10$.
- **Boundary Visualization:** Plots of the non-linear decision boundaries with the support vectors highlighted.

## Results
### RBF Kernel Output
![SVM RBF Boundary](svm_rbf.png)

### Polynomial Kernel Output
![SVM Poly Boundary](svm_poly.png)
