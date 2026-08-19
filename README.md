Primal Soft-Margin SVM with CVXPY

This project implements the primal Soft-Margin Support Vector Machine (SVM) as a Convex Quadratic Program (QP) using CVXPY, and benchmarks the result directly against scikit-learn's LinearSVC.

The project focuses on connecting the mathematical formulation of SVM with its actual optimization-based implementation.
**Dataset**

A synthetic binary classification dataset was created specifically to demonstrate Soft-Margin SVM behavior.

Dataset characteristics
300 samples
2 features
2 classes
1 cluster per class
Class separation: 1.2
Label noise: 8%
Train/test split: 80/20
Random state: 42

The data intentionally contains overlap and noise, making a Soft-Margin SVM more appropriate than a Hard-Margin SVM.

The two-dimensional feature space also allows the learned decision boundary to be visualized directly.
