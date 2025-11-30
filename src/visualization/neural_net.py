
import matplotlib.pyplot as plt
from paths import FIGURES_DIR


def plot_loss (train_loss, valid_loss):
    """
    plot training loss vs validation loss by epoch
    """

    plt.figure(figsize=(6,4))
    plt.plot(train_loss, label="Training loss")
    plt.plot(valid_loss, label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation loss by Epoch")

    plt.grid(True)
    plt.legend()

    save_path = FIGURES_DIR / "nn-loss.png"

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def plot_accuracy (training, validation):
    """
    Plot training accuracy vs validation accuracy by epoch
    """

    plt.figure(figsize=(6,4))
    plt.plot(training, label="Training accuracy")
    plt.plot(validation, label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation accuracy by Epoch")

    plt.grid(True)
    plt.legend()

    save_path = FIGURES_DIR / "nn-accuracy.png"

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()