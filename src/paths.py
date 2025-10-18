
from dataclasses import dataclass
import pathlib

def ensure_dir (dir_path: str):
    pathlib.Path(dir_path).mkdir(parents=True, exist_ok=True)

# Python is maybe the worst programming language of all time.
@dataclass
class Paths:
    @dataclass
    class LeukemiaDataset:
        train = "data/leukemia_dataset/data_set_ALL_AML_train.csv"
        test = "data/leukemia_dataset/data_set_ALL_AML_independent.csv"

        actual = "data/leukemia_dataset/actual.csv"

    @dataclass
    class PreprocessedDataset: 
        def ensure_dir():
            return ensure_dir("data/preprocessed")

        train = "data/preprocessed/train.csv"
        test = "data/preprocessed/test.csv"