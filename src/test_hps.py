import pandas as pd
from visualization import hps_acc as vhps
from paths import Paths

train = pd.read_csv(Paths.PreprocessedDataset.train)
test  = pd.read_csv(Paths.PreprocessedDataset.test)

X_train, y_train = train.iloc[:, :-1].values, train.iloc[:, -1].values
X_test,  y_test  = test.iloc[:,  :-1].values, test.iloc[:,  -1].values

grid = {
    "max_depth":        [1, 2, 3, 5, 7, None],
    "min_samples_leaf": [1, 2, 4, 8],
    "n_estimators":     [1, 3, 5, 10, 20, 50],
    "random_state":     [32],
}

results = vhps.grid_search_cv(X_train, y_train, X_test, y_test, grid)

# Table
print(results.sort_values("test_acc", ascending=False).head(20))

# 3D plot of val accuracy
fig = vhps.plot_3D(results, x="max_depth", y="min_samples_leaf", z="n_estimators",
                   colour="val_acc", title="Validation accuracy")
fig.savefig("val_acc_3d.png", dpi=150)

# 3D plot of test accuracy
fig2 = vhps.plot_3D(results, x="max_depth", y="min_samples_leaf", z="n_estimators",
                    colour="test_acc", title="Test accuracy")
fig2.savefig("test_acc_3d.png", dpi=150)