
import matplotlib.pyplot as plt
from paths import FIGURES_DIR


def plot_loss (train_loss, valid_loss, title, filename):
    """
    plot training loss vs validation loss by epoch
    """

    plt.figure(figsize=(6,4))
    plt.plot(train_loss, label="Training loss")
    plt.plot(valid_loss, label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)

    plt.grid(True)
    plt.legend()

    save_path = FIGURES_DIR / filename

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def plot_accuracy (training, validation, title, filename):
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

    save_path = FIGURES_DIR / filename

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()