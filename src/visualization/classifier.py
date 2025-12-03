"""
Plot and save a confusion matrix for any given set of predictions and labels.
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from util import Paths

def plot_confusion_matrix(y_labels, predictions, title: str, save_path):
    """
    Confusion matrix for random forest classifier
    """
    plt.figure(figsize=(8,6))
    ConfusionMatrixDisplay.from_predictions(y_labels, predictions, display_labels=["ALL", "AML"])
    plt.title(title)
    plt.savefig(save_path, dpi = 300, bbox_inches = 'tight')
    plt.close()

def plot_importances(importances, train: pd.DataFrame, top_k: int = 20):
    """
    Create and save a plot of the most important features in the space
    """
    feature_names = train.columns[:-1] # ignore label

    df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    })

    df = df.sort_values("importance", ascending=False).head(top_k)

    plt.figure(figsize=(8,6))
    plt.barh(df["feature"], df["importance"])
    plt.gca().invert_yaxis()
    plt.title(f"Top {top_k} Most Important Features (Random Forest)")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    save_path = Paths.Figures.feature_importance
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_loss(train_loss, valid_loss, title, save_path):
    """
    Plot training vs validation metrics over epochs.
    """

    plt.figure(figsize=(6,4))
    plt.plot(train_loss, label="Training loss")
    plt.plot(valid_loss, label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)

    plt.grid(True)
    plt.legend()

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def plot_accuracy (training, validation, title, save_path):
    """
    Plot training accuracy vs validation accuracy by epoch
    """

    plt.figure(figsize=(6,4))
    plt.plot(training, label="Training accuracy")
    plt.plot(validation, label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(title)

    plt.grid(True)
    plt.legend()

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()