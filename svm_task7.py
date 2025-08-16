
import argparse
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import classification_report, accuracy_score
from sklearn.decomposition import PCA

def plot_decision_boundary(clf, X, y, title, out_path):
    # Assumes X is 2D (two features), y is 1D
    # Create a mesh
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400),
                         np.linspace(y_min, y_max, 400))
    # Predict over mesh
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure()
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=20, edgecolor='k')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def main(args):
    # Load data
    df = pd.read_csv(args.data)
    # Choose two informative features for 2D visualization
    # Using 'mean radius' and 'mean texture' if present; else take first two numeric features
    feature_candidates = [col for col in df.columns if col not in ['label']]
    if 'mean radius' in df.columns and 'mean texture' in df.columns:
        feats2d = ['mean radius', 'mean texture']
    else:
        feats2d = feature_candidates[:2]
    X2 = df[feats2d].values
    y = df['label'].values

    # Train/test split
    X2_train, X2_test, y_train, y_test = train_test_split(X2, y, test_size=0.2, random_state=42, stratify=y)

    # Pipelines for scaling + SVM
    linear_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', LinearSVC(C=1.0, random_state=42))
    ])

    rbf_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(kernel='rbf', C=1.0, gamma='scale', probability=False, random_state=42))
    ])

    # Fit models
    linear_pipeline.fit(X2_train, y_train)
    rbf_pipeline.fit(X2_train, y_train)

    # Evaluate
    y_pred_lin = linear_pipeline.predict(X2_test)
    y_pred_rbf = rbf_pipeline.predict(X2_test)
    print("=== Linear SVM (2D features) ===")
    print("Accuracy:", accuracy_score(y_test, y_pred_lin))
    print(classification_report(y_test, y_pred_lin))

    print("=== RBF SVM (2D features) ===")
    print("Accuracy:", accuracy_score(y_test, y_pred_rbf))
    print(classification_report(y_test, y_pred_rbf))

    # Cross-validation
    cv_lin = cross_val_score(linear_pipeline, X2, y, cv=5, scoring='accuracy')
    cv_rbf = cross_val_score(rbf_pipeline, X2, y, cv=5, scoring='accuracy')
    print("CV Accuracy (Linear):", cv_lin.mean(), "+/-", cv_lin.std())
    print("CV Accuracy (RBF):", cv_rbf.mean(), "+/-", cv_rbf.std())

    # Hyperparameter tuning on RBF
    param_grid = {
        'svm__C': [0.1, 1, 10, 100],
        'svm__gamma': ['scale', 0.01, 0.1, 1, 10]
    }
    grid = GridSearchCV(rbf_pipeline, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid.fit(X2, y)
    print("=== Grid Search (RBF) Best Params ===")
    print(grid.best_params_)
    print("Best CV Accuracy:", grid.best_score_)

    # Fit best model and plot decision boundary
    best_clf = grid.best_estimator_
    # Fit on all data for visualization
    best_clf.fit(X2, y)
    plot_decision_boundary(linear_pipeline, X2, y, f"Linear SVM Decision Boundary ({feats2d[0]} vs {feats2d[1]})", args.out_prefix + "_linear_boundary.png")
    plot_decision_boundary(best_clf, X2, y, f"RBF SVM Decision Boundary (Best Grid) ({feats2d[0]} vs {feats2d[1]})", args.out_prefix + "_rbf_boundary.png")

    # ----- BONUS: Full-feature modeling with PCA for quick baseline (not required for boundary plot) -----
    # Standardize + PCA (2D) for plotting nonlinearly separable embedding
    numeric_cols = [c for c in df.columns if c != 'label']
    X_full = df[numeric_cols].values
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_full)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(Xs)

    # Train RBF on PCA space (for an alternative boundary view)
    rbf_pca = SVC(kernel='rbf', C=grid.best_params_['svm__C'], gamma=grid.best_params_['svm__gamma'], random_state=42)
    rbf_pca.fit(X_pca, y)
    plot_decision_boundary(rbf_pca, X_pca, y, "RBF SVM on PCA(2) of Full Features", args.out_prefix + "_rbf_pca_boundary.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="breast_cancer_clean.csv", help="Path to CSV dataset")
    parser.add_argument("--out_prefix", type=str, default="svm_task7", help="Prefix for saved figures")
    args = parser.parse_args()
    main(args)
