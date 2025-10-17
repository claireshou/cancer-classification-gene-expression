
from dataclasses import dataclass

# Python is maybe the worst programming language of all time.
@dataclass
class Paths:
    @dataclass
    class LeukemiaDataset:
        train = "data/leukemia_dataset/data_set_ALL_AML_train.csv"
        test = "data/leukemia_dataset/data_set_ALL_AML_train.csv"

        actual = "data/leukemia_dataset/actual.csv"

    @dataclass
    class PreprocessedDataset: 
        train = "data/preprocessed/train.csv"
        test = "data/preprocessed/test.csv"