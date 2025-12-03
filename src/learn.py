
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from model import GeneClassifier, train_epochs
from util import Paths, set_seed, split_df, get_important_features, kfold
import torch
from sklearn.ensemble import RandomForestClassifier

from visualization import preprocess as ppv
from visualization import classifier as clv

def learn_forest (train: tuple[np.ndarray], test: tuple[np.ndarray], matrix_title=None, matrix_save_path=None):
    """
    Fit a random forest to the full training set
    """

    (train_features, train_labels) = train
    (test_features, test_labels) = test

    classifier = RandomForestClassifier(max_depth=2, min_samples_leaf=1, n_estimators=128, random_state=32)
    classifier.fit(train_features, train_labels)

    # test the classifier
    predictions = classifier.predict(test_features)

    if not matrix_save_path is None: 
        clv.plot_confusion_matrix(test_labels, predictions, matrix_title, matrix_save_path)

    # TODO ok so these are np values but whatever man
    return classifier, predictions.ravel(), test_labels

def learn_neural (train: tuple[np.ndarray, np.ndarray], test: tuple[np.ndarray, np.ndarray], loss_file_name=None, accuracy_file_name=None, minimal=False):
    """
    Train a neural network
    """

    (train_features, train_labels) = train
    (test_features, test_labels) = test

    X_train, X_val, Y_train, Y_val = train_test_split(
        train_features,
        train_labels,
        test_size=0.1, # 10% validation but maybe this whole thing changes for k-fold cv....
        random_state=32,
        stratify=train_labels  # IMPORTANT!!!!!! for class imbalance
    )

    model = GeneClassifier(train_features.shape[1])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    (train_loss, train_accuracy, valid_loss, valid_accuracy) = train_epochs(model, optimizer, (X_train, Y_train), (X_val, Y_val), 200)

    if not loss_file_name is None:
        if minimal == True:
                clv.plot_loss(train_loss, valid_loss, "Loss Curves on Reduced Feature Set", loss_file_name)
        else:
             clv.plot_loss(train_loss, valid_loss, "Loss Curves on Full Feature Set", loss_file_name)
    if not accuracy_file_name is None:
        if minimal == True:
                clv.plot_accuracy(train_accuracy, valid_accuracy, "Accuracy Curves on Reduced Feature Set", accuracy_file_name)
        else:
             clv.plot_accuracy(train_accuracy, valid_accuracy, "Accuracy Curves on Full Feature Set", accuracy_file_name)

    # evaluating NN
    model.eval()

    X_test = torch.from_numpy(test_features).float()
    Y_test = torch.from_numpy(test_labels).float().unsqueeze(1)

    with torch.no_grad():
        logits = model(X_test)
        preds = (logits >= 0).float()

    test_accuracy = (preds == Y_test).float().mean().item()
    print(test_accuracy)

    # TODO NN Confusion matrix

    return model, preds, test_labels

def main():
    set_seed(32)

    # Load the preprocessed training and training datasets
    train_df = pd.read_csv(Paths.PreprocessedDataset.train)
    train_df = train_df.drop(train_df.columns[0], axis=1)
    test_df = pd.read_csv(Paths.PreprocessedDataset.test)
    test_df = test_df.drop(test_df.columns[0], axis=1)

    # Split testing & training datasets, and plot their class balances
    (train_features, train_labels) = split_df(train_df)
    ppv.plot_class_balance(train_labels, "Training Data Class Balance", Paths.Figures.train_class_balance)
    (test_features, test_labels) = split_df(test_df)
    ppv.plot_class_balance(test_labels, "Test Data Class Balance", Paths.Figures.test_class_balance)

    # Do a PCA on the training dataset and plot that
    ppv.plot_pca_variance(train_features)
    ppv.plot_pca_projection(train_features, train_labels)

    # Form dataset tuples to pass into training helpers
    train = (train_features, train_labels)
    test = (test_features, test_labels)

    """
    Learn random forest classifiers
    """
    # Train a full-fat classifier
    classifier, _, _ = learn_forest(train, test, "CM for RF Classifier", Paths.Figures.rf_full_mat)

    total_nodes = sum(tree.tree_.node_count for tree in classifier.estimators_)
    print(f"Model Complexity: {total_nodes} total nodes across {classifier.n_estimators} trees.")

    # feature importances (for feature selection)
    importances = classifier.feature_importances_
    clv.plot_importances(importances, train_df)

    # Form new 'important features only' tuples 
    (important_train_features, important_test_features) = get_important_features(importances, train_df, test_df)
    important_train = (important_train_features, train_labels)
    important_test = (important_test_features, test_labels)

    # Train a minimal classifier
    learn_forest(important_train, important_test, "CM for Reduced RF Classifier", Paths.Figures.rf_min_mat)

    (k_forest_pred, k_forest_labels) = kfold(learn_forest, train)

    clv.plot_confusion_matrix(k_forest_labels, k_forest_pred, "Confusion matrix for Random Forest Classifier with k=10 folds", Paths.Figures.rf_kfold_mat)

    """
    Learn neural networks
    """
    (full_model, f_preds, labels) = learn_neural(train, test, Paths.Figures.nn_full_loss, Paths.Figures.nn_full_accuracy)
    clv.plot_confusion_matrix(labels, f_preds, "CM for NN Classifier", Paths.Figures.nn_full_conf_mat)

    (red_model, r_preds, labels) = learn_neural(important_train, important_test, Paths.Figures.nn_min_loss, Paths.Figures.nn_min_accuracy, True)
    clv.plot_confusion_matrix(labels, r_preds, "CM for Reduced NN Classifier", Paths.Figures.nn_red_conf_mat)

if __name__ == "__main__":
    main()