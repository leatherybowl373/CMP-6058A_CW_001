"""
Group : B13 (IDs: 100430639, 100432516, 100463712, 100463800)
Author : Tommy Bullard (100463712)
On : 2026-11-30
Aim : Feature engineering with PCA: see how many components keep most of
the information, plot the letters in 2D, and check whether fewer
features still give good kNN accuracy
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

from preprocessing import load_dataset

RANDOM_STATE = 2026
N_FOLDS = 5


def scree_plot(X_train):
    pca_full = PCA(random_state=RANDOM_STATE).fit(X_train)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    fig, ax = plt.subplots()
    ax.plot(range(1, len(cum_var)+1), cum_var, marker="o")
    ax.axhline(0.85, color="red", linestyle="--", label="85% threshold")
    ax.set_xlabel("Number of components"); ax.set_ylabel("Cumulative explained variance")
    ax.set_title("PCA scree plot"); ax.legend()
    plt.tight_layout(); plt.savefig("pca_scree.png"); plt.show()
    for i, v in enumerate(cum_var, 1):
        print(f"PC{i}: {v:.3f}")

    for i, v in enumerate(cum_var, 1):
        if v >= 0.85:
            print(f"Components needed for 85% variance: {i}")
            return i


def plot_2d(X_train, y_train):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_train)
    letters = sorted(set(y_train))
    colours = [letters.index(letter) for letter in y_train]
    fig, ax = plt.subplots()
    ax.scatter(X_pca[:,0], X_pca[:,1], c=colours, cmap="viridis", s=25, alpha=0.8)
    ax.set_title(f"Letters after PCA (explained var = {pca.explained_variance_ratio_.sum():.1%})")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    plt.tight_layout(); plt.savefig("pca_2d.png"); plt.show()


def accuracy_vs_components(X_train, y_train, n85):
    cv = KFold(n_splits=N_FOLDS, shuffle=False)
    n_values = sorted(set([2, 5, 10, n85, 20, 30, X_train.shape[1]]))
    mean_scores = []
    for n in n_values:
        pca = PCA(n_components=n, random_state=RANDOM_STATE)
        X_reduced = pca.fit_transform(X_train)
        mean_cv = cross_val_score(KNeighborsClassifier(n_neighbors=5),
                                  X_reduced, y_train, cv=cv).mean()
        mean_scores.append(mean_cv)
        print(f"{n} components, mean cv accuracy: {mean_cv:.3f}")

    fig, ax = plt.subplots()
    ax.plot(n_values, mean_scores, marker="o")
    ax.set_xlabel("Number of PCA components"); ax.set_ylabel(f"{N_FOLDS}-fold CV accuracy (kNN, k=5)")
    ax.set_title("Accuracy vs number of PCA components")
    plt.tight_layout(); plt.savefig("pca_accuracy.png"); plt.show()


def tester():
    X_train, X_test, y_train, y_test = load_dataset()
    n85 = scree_plot(X_train)
    plot_2d(X_train, y_train)
    accuracy_vs_components(X_train, y_train, n85)


if __name__ == "__main__":
    tester()