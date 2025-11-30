
import pandas as pd
import numpy as np
from paths import Paths
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA
from model import GeneClassifier, train_epochs
from util import set_seed
import torch

from visualization import preprocess_vis as ppv
from visualization import neural_net as nnv

# Split features & labels
def split_df(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    features = df.iloc[:, :-1].values
    labels = df.iloc[:, -1].values
    return (features, labels)

def get_accuracy(predictions, test_labels):
    return np.mean(predictions == test_labels)*100

# Load the preprocessed training and training datasets
train = pd.read_csv(Paths.PreprocessedDataset.train)
train = train.drop(train.columns[0], axis=1)
test = pd.read_csv(Paths.PreprocessedDataset.test)
test = test.drop(test.columns[0], axis=1)

(train_features, train_labels) = split_df(train)
print(train_features.shape) # printing for number of features
ppv.plot_class_balance(train_labels, "Training Data Class Balance")
ppv.plot_pca_variance(train_features)
ppv.plot_pca_projection(train_features, train_labels)

def kfold_train (dataset: tuple[np.ndarray, np.ndarray], k=10, random_state=32) -> tuple[np.ndarray, np.ndarray]:
    """
    Perform k-fold validation training.

    I LOVE KWARGS!!!
    """

    features, labels = dataset

    all_predictions = None
    all_labels = None
    
    # get train and validate indices
    kf = KFold(n_splits= k, shuffle=True, random_state=random_state)
    # iterate over train and validation folds
    for (train_ind, valid_ind) in kf.split(features, labels):
        X_train, X_valid = features[train_ind], features[valid_ind]
        Y_train, Y_valid = labels[train_ind], labels[valid_ind]

        classifier = RandomForestClassifier(n_estimators=100, random_state=random_state)
        classifier.fit(X_train, Y_train)

        y_pred = classifier.predict(X_valid)

        if all_predictions is None:
            all_predictions = y_pred
        else:
            all_predictions = np.concatenate((all_predictions, y_pred))

        if all_labels is None:
            all_labels = Y_valid
        else:
            all_labels = np.concatenate((all_labels, Y_valid))
            
    return (all_predictions, all_labels)

k = 10
(k_predictions, k_labels) = kfold_train((train_features, train_labels), k)

# evaluate mean score for kfold
avg_score = get_accuracy(k_predictions, k_labels)
print(f"{k}-fold mean accuracy: {round(avg_score)}%")

# confusion matrix for the k-fold classifier
ppv.plot_confusion_matrix(k_labels, k_predictions, "k-fold-confusion-matrix.png", title_suffix=f"with k={k} folds")

# refit on full
final_classifier = RandomForestClassifier(n_estimators=100, random_state=32)
final_classifier.fit(train_features, train_labels)

# feature importances (for feature selection)
importances = final_classifier.feature_importances_
feature_names = train.columns[:-1] # ignore label

feat_imp_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

ppv.plot_feature_importances(feat_imp_df)

# test the classifier
(test_features, test_labels) = split_df(test)
ppv.plot_class_balance(test_labels, "Test Data Class Balance")

predictions = final_classifier.predict(test_features)

ppv.plot_confusion_matrix(test_labels, predictions)

test_acc = get_accuracy(predictions, test_labels)
test_total = test_labels.size
test_correct = round(test_total*(test_acc/100))

print(f"Testing result: {test_correct} of {test_total} predicted correctly ({round(test_acc)}%)")



# Retrain the classifier on the 20 most important features
index_importances = [(index, importance) for index, importance in enumerate(importances)]
index_importances.sort(key=lambda tpl : tpl[1], reverse=True)

important_indices = [index for (index, _) in index_importances[:20]]

important_train_features = train.iloc[:, important_indices]
important_test_features = test.iloc[:, important_indices]

minimal_classifier = RandomForestClassifier(n_estimators=100, random_state=32)
minimal_classifier.fit(important_train_features, train_labels)

predictions = minimal_classifier.predict(important_test_features)

accuracy = get_accuracy(test_labels, predictions)

print(f"Minimal classifier accuracy: {round(accuracy)}%")

ppv.plot_confusion_matrix(test_labels, predictions, "minimal-confusion-matrix.png", "With 20 selected features")


# Train a neural network
set_seed(32)

model = GeneClassifier(train_features.shape[1])

optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

(train_loss, train_accuracy, valid_loss, valid_accuracy) = train_epochs(model, optimizer, (train_features, train_labels), (test_features, test_labels), 100)

nnv.plot_loss(train_loss, valid_loss)
nnv.plot_accuracy(train_accuracy, valid_accuracy)