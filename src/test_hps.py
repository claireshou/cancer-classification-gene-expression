import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from visualization import hps_acc as vhps
from paths import Paths

# data
train = pd.read_csv(Paths.PreprocessedDataset.train)
test  = pd.read_csv(Paths.PreprocessedDataset.test)

X_full, y_train = train.iloc[:, :-1], train.iloc[:, -1]
X_test_full, y_test = test.iloc[:, :-1], test.iloc[:, -1]

# feature selection (zingle)
rf_temp = RandomForestClassifier(n_estimators=100, random_state=32)
rf_temp.fit(X_full, y_train)
importances = rf_temp.feature_importances_

top20_idx = np.argsort(importances)[-20:]
X_train = X_full.iloc[:, top20_idx]
X_test  = X_test_full.iloc[:, top20_idx]

grid = {
    "max_depth":        [1, 2, 3, 4, 6, 8, 12, 16],
    "min_samples_leaf": [1, 2, 4, 8],
    "n_estimators":     [1, 2, 4, 8, 16, 32, 64, 128, 256],
    "random_state":     [32],
}

results = vhps.grid_search_cv(X_train.values, y_train.values,
                              X_test.values,  y_test.values, grid)

# Print table
print(results.sort_values("test_acc", ascending=False).head(20))

# Visuals
results_clean = results.dropna(subset=["max_depth"]).copy()

# 3-D
fig_3d_val = vhps.plot_3D(results_clean, x="max_depth", y="min_samples_leaf", z="n_estimators",
                          colour="val_acc", title="Validation accuracy (20 best features)")
fig_3d_val.savefig("val_acc_3d_top20.png", dpi=150)

fig_3d_test = vhps.plot_3D(results_clean, x="max_depth", y="min_samples_leaf", z="n_estimators",
                           colour="test_acc", title="Test accuracy (20 best features)")
fig_3d_test.savefig("test_acc_3d_top20.png", dpi=150)

# Parallel Coordinates
fig_par_val = vhps.plot_parallel(
    results_clean,
    cols=["max_depth", "min_samples_leaf", "n_estimators", "val_acc"],
    metric="val_acc",
    title="Hyper-parameters vs validation accuracy (20 best features)",
)
fig_par_val.figure.savefig("val_acc_parallel_top20.png", dpi=150, bbox_inches="tight")

fig_par_test = vhps.plot_parallel(
    results_clean,
    cols=["max_depth", "min_samples_leaf", "n_estimators", "test_acc"],
    metric="test_acc",
    title="Hyper-parameters vs test accuracy (20 best features)",
)
fig_par_test.figure.savefig("test_acc_parallel_top20.png", dpi=150, bbox_inches="tight")