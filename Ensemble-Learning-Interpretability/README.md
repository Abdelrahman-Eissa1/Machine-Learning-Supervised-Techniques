# Ensemble Learning: Boosting theory & Random Forest Interpretability

This module provides a dual-focus study on Ensemble Learning: a mathematical derivation of **AdaBoostM1** as a forward-stagewise additive model and a practical study of **Random Forests** (scikit-learn) for image classification.

## 🧪 Theoretical Foundation: AdaBoost
- **Forward Stagewise Modeling:** Derivation (written part of the exercise) showing that AdaBoost minimizes exponential loss by iteratively weighting misclassified instances.
- **Weight Update Logic:** Detailed analysis of how the $\alpha$ parameter (classifier contribution) is derived from the error rate.

## 🛠 Practical Implementation: Random Forests
- **Binary Classification:** Distinguishing between 'Dresses' and 'Bags' in the Fashion MNIST dataset.
- **Model Interpretability:** Utilizing `feature_importances_` to visualize which pixels (features) the forest prioritizes to distinguish shapes.
- **Class filtering:** Selecting only the two classes from the full dataset with boolean masks.

## 📊 Visualizing Decisions
The heatmap below shows the "Average Dress" vs "Average Bag" and the corresponding Feature Importance map. Bright spots in the importance map indicate pixels that the Random Forest uses most heavily to make its classification.

![Feature Importance Map](feature_importance_map.png)
