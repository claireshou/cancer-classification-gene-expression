import torch
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from dataclasses import dataclass
from pathlib import Path

def ensure_dir (dir_path: str):
    dir_path.mkdir(parents=True, exist_ok=True)

    return dir_path

BASE_DIR = Path(__file__).resolve().parent.parent

# Python is maybe the worst programming language of all time.
@dataclass
class Paths:
    @dataclass
    class LeukemiaDataset:
        base = ensure_dir(BASE_DIR / "data" / "leukemia_dataset")

        train = base / "data_set_ALL_AML_train.csv"
        test = base / "data_set_ALL_AML_independent.csv"
        actual = base / "actual.csv"

    @dataclass
    class PreprocessedDataset:
        base = ensure_dir(BASE_DIR / "data" / "preprocessed")

        train = base / "train.csv"
        test = base / "test.csv"

    @dataclass
    class Figures: 
        base = ensure_dir(BASE_DIR / "figures") 

        feature_importance = base / "rf-feature-importance.png"

        train_class_balance = base / "pre-train-class-balance.png"
        test_class_balance = base / "pre-test-class-balance.png"

        rf_kfold_mat = base / "rf-kfold-confusion-mat.png"
        rf_full_mat = base / "rf-full-confusion-mat.png"
        rf_min_mat = base / "rf-min-confusion-mat.png"

        pca_variance = base / "pre-pca-variance.png"
        pca_projection = base / "pre-pca-projection.png"

        nn_full_loss = base / "nn-full-loss.png"
        nn_full_accuracy = base / "nn-full-accuracy.png"
        nn_min_loss = base / "nn-min-loss.png"
        nn_min_accuracy = base / "nn-min-accuracy.png"
        nn_full_conf_mat = base / "nn-full-confusion-mat.png"
        nn_red_conf_mat = base / "nn-red-confusion-mat.png"

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def split_df(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Split features & labels from a pandas dataframe
    """
    features = df.iloc[:, :-1].values
    labels = df.iloc[:, -1].values
    return (features, labels)

def get_important_features(importances, train: pd.DataFrame, test: pd.DataFrame, count: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """
    Given the importances of the feature space, return the training and testing
    sets with only <count> most important columns 
    """

    index_importances = [(index, importance) for index, importance in enumerate(importances)]
    index_importances.sort(key=lambda tpl : tpl[1], reverse=True)

    important_indices = [index for (index, _) in index_importances[:count]]

    important_train_features = train.iloc[:, important_indices].values
    important_test_features = test.iloc[:, important_indices].values

    return (important_train_features, important_test_features)

def kfold_iter (dataset: tuple[np.ndarray, np.ndarray], k: int = 10, random_state: int = 32):
    """
    Generator function for k-fold validation split
    """

    features, labels = dataset

    kf = KFold(n_splits=k, shuffle=True, random_state=random_state)
    for (train_ind, valid_ind) in kf.split(features, labels):
        X_train, X_valid = features[train_ind], features[valid_ind]
        Y_train, Y_valid = labels[train_ind], labels[valid_ind]

        yield ((X_train, Y_train), (X_valid, Y_valid))

def kfold(train_model: callable, dataset: tuple[np.ndarray, np.ndarray], k: int = 10, random_state: int = 32):
    all_predictions = []
    all_labels = []

    for (train, validate) in kfold_iter(dataset, k, random_state):
        _, predictions, labels = train_model(train, validate)

        all_predictions.extend(predictions)
        all_labels.extend(labels)

    return (all_predictions, all_labels)