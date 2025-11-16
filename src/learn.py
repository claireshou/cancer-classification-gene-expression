# TODO wip from: https://www.geeksforgeeks.org/dsa/random-forest-classifier-using-scikit-learn/

import pandas as pd
import numpy as np
from paths import Paths
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold

from visualization import preprocess_vis as ppv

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

print(train)
print(test)

(train_features, train_labels) = split_df(train)
print(train_features.shape) # printing for number of features
ppv.plot_class_balance(train_labels, "Training Data Class Balance")
ppv.plot_pca_variance(train_features)
ppv.plot_pca_projection(train_features, train_labels)


# get train and validate indices
k = 10
kf = KFold(n_splits= k, shuffle= True, random_state= 32)
scores = []
# iterate over train and validation folds
for fold, (train_ind, valid_ind) in enumerate(kf.split(train_features, train_labels)):
    X_train, X_valid = train_features[train_ind], train_features[valid_ind]
    Y_train, Y_valid = train_labels[train_ind], train_labels[valid_ind]

    classifier = RandomForestClassifier(n_estimators=100, random_state=32)
    classifier.fit(X_train, Y_train)

    y_pred = classifier.predict(X_valid)
    
    # get fold accuracy and add to scores list
    fold_acc = get_accuracy(y_pred, Y_valid)
    scores.append(fold_acc)

# evaluate mean score for kfold
avg_score = np.mean(scores)
print(f"{k}-fold mean accuracy: {round(avg_score)}%")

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