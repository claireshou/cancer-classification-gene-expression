import pandas as pd
from paths import Paths
from sklearn.preprocessing import StandardScaler

# loading training and testing dataset
df_train = pd.read_csv(Paths.LeukemiaDataset.train)
df_test = pd.read_csv(Paths.LeukemiaDataset.test)

# drop call columns because they are mainly for "human interpretability"
train_call_col = [col for col in df_train.columns if "call" in col]
test_call_col = [col for col in df_test.columns if "call" in col]
df_train.drop(train_call_col, axis=1, inplace=True)
df_test.drop(test_call_col, axis=1, inplace=True)

# drop gene description (redundant Gene Accession Number is good enough)
df_train.drop('Gene Description', axis=1, inplace=True)
df_test.drop('Gene Description', axis=1, inplace=True)


# transpose data to such that each row is a patient and reset column name
df_train_t = df_train.set_index('Gene Accession Number').T
df_test_t = df_test.set_index('Gene Accession Number').T


# add ground truth labels to train data
df_gt = pd.read_csv(Paths.LeukemiaDataset.actual)
df_gt['cancer_type'] = df_gt['cancer'].apply(lambda x: 1 if x == 'AML' else 0) # ALL is 0 and AML is 1 (binary classification)

df_train_t.index = df_train_t.index.astype(int)
df_test_t.index = df_test_t.index.astype(int)
df_train_t = pd.merge(df_train_t, df_gt[['patient', 'cancer_type']], left_index=True, right_on='patient').drop(columns='patient')
df_test_t = pd.merge(df_test_t, df_gt[['patient', 'cancer_type']], left_index=True, right_on='patient').drop(columns='patient')


# Apply normalization
scaler = StandardScaler()
train_columns = df_train_t.columns[:-1]
df_train_t[train_columns] = scaler.fit_transform(df_train_t[train_columns])
test_columns = df_test_t.columns[:-1]
df_test_t[test_columns] = scaler.transform(df_test_t[test_columns])

# make sure the preprocessed directory exists
Paths.PreprocessedDataset.ensure_dir()

# Save to new CSV files
df_train_t.to_csv(Paths.PreprocessedDataset.train)
df_test_t.to_csv(Paths.PreprocessedDataset.test)