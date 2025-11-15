# TODO wip from: https://www.geeksforgeeks.org/dsa/random-forest-classifier-using-scikit-learn/

import pandas as pd
import numpy as np
from paths import Paths
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold

# Split features & labels
def split_df(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    features = df.iloc[:, :-1].values
    labels = df.iloc[:, -1].values
    return (features, labels)

def get_accuracy(predictions, test_labels):

    return np.mean(predictions == test_labels)*100

# Load the preprocessed training and training datasets
train = pd.read_csv(Paths.PreprocessedDataset.train)
test = pd.read_csv(Paths.PreprocessedDataset.test)

(train_features, train_labels) = split_df(train)

# train the classifier
# random_state creates predictable training results

classifier = RandomForestClassifier(n_estimators=100, random_state=32)

# get train and validate indices
k = 10
kf = KFold(n_splits= k, shuffle= True, random_state= 32)
scores = []
# iterate over train and validation folds
for fold, (train_ind, valid_ind) in enumerate(kf.split(train_features, train_labels)):
    X_train, X_valid = train_features[train_ind], train_features[valid_ind]
    Y_train, Y_valid = train_labels[train_ind], train_labels[valid_ind]

    classifier.fit(X_train, Y_train)

    y_pred = classifier.predict(X_valid)
    
    # get fold accuracy and add to scores list
    fold_acc = get_accuracy(y_pred, Y_valid)
    scores.append(fold_acc)

# evaluate mean score for kfold
avg_score = np.mean(scores)
print(f"{k}-fold mean accuracy: {round(avg_score)}%")


# test the classifier
(test_features, test_labels) = split_df(test)

predictions = classifier.predict(test_features)

test_acc = get_accuracy(predictions, test_labels)
test_total = test_labels.size
test_correct = round(test_total*(test_acc/100))

print(f"Testing result: {test_correct} of {test_total} predicted correctly ({round(test_acc)}%)")