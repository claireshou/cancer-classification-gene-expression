import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay
from paths import FIGURES_DIR

def plot_class_balance(labels, title):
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
    filename = f"{title.replace(' ', '-')}.png"
    save_path = FIGURES_DIR / filename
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
    save_path = FIGURES_DIR / "pca-explained-variance.png"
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
    save_path = FIGURES_DIR / "pca-projection.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_feature_importances(df, top_k=20):
    """
    horizontal bar chart of top k important features for classification
    """
    df = df.sort_values("importance", ascending=False).head(top_k)

    plt.figure(figsize=(8,6))
    plt.barh(df["feature"], df["importance"])
    plt.gca().invert_yaxis()
    plt.title(f"Top {top_k} Most Important Features (Random Forest)")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    save_path = FIGURES_DIR / "feature-importance.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_confusion_matrix(y_labels, predictions, file_name="confusion-matrix.png", title_suffix=None):
    """
    Confustion matrix for random forest classifier
    """
    title = "Confusion matrix for random forest classifier"
    if title_suffix:
        title = title + " " + title_suffix

    plt.figure(figsize=(8,6))
    save_path = FIGURES_DIR / file_name
    ConfusionMatrixDisplay.from_predictions(y_labels, predictions, display_labels=["ALL", "AML"])
    plt.title(title)
    plt.savefig(save_path, dpi = 300, bbox_inches = 'tight')
    plt.close()