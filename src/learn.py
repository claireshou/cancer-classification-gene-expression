# TODO wip from: https://www.geeksforgeeks.org/dsa/random-forest-classifier-using-scikit-learn/

import pandas as pd
import numpy as np
from paths import Paths
from sklearn.ensemble import RandomForestClassifier

# Split features & labels
def split_df(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    features = df.iloc[:, :-1].values
    labels = df.iloc[:, -1].values
    return (features, labels)

# Load the preprocessed training and training datasets
train = pd.read_csv(Paths.PreprocessedDataset.train)
test = pd.read_csv(Paths.PreprocessedDataset.test)

(train_features, train_labels) = split_df(train)

# train the classifier
# random_state creates predictable training results
classifier = RandomForestClassifier(n_estimators=100, random_state=32)
classifier.fit(train_features, train_labels)


# test the classifier
(test_features, test_labels) = split_df(test)

predictions = classifier.predict(test_features)

test_total = test_labels.size
test_correct = 0
# Iterate over True/False values
for correct in predictions == test_labels:
    if correct:
        test_correct = test_correct + 1

print(f"Testing result: {test_correct} of {test_total} predicted correctly ({round(test_correct/test_total * 100)}%)")