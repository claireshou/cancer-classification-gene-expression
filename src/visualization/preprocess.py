"""
Data Preprocessing Script.
Cleans gene expression data, merges with truth labels,
normalizes features, and saves prepared datasets.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from util import Paths

def plot_class_balance(labels, title, save_path):
    """
    bar chart for the count of each unique class label
    """
    # count each class
    unique, counts = np.unique(labels, return_counts=True)
    plt.figure(figsize=(6, 4))
    plt.bar(["ALL", "AML"], counts)
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.title(title)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_pca_variance(features):
    """
    plots variance explained by number of components
    """
    pca = PCA().fit(features)
    plt.figure(figsize=(6,4))
    plt.plot(np.cumsum(pca.explained_variance_ratio_), marker='o')
    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.title("PCA Explained Variance")
    plt.grid(True)
    save_path = Paths.Figures.pca_variance
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_pca_projection(features, labels, title="PCA Projection"):
    """
    plots the pca project - looking for linear separability
    """
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(features)

    plt.figure(figsize=(6,5))
    scatter = plt.scatter(reduced[:,0], reduced[:,1], c=labels, cmap="viridis", alpha=0.7)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(title)
    plt.colorbar(scatter, label="Class")
    save_path = Paths.Figures.pca_projection
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
