
from dataclasses import dataclass
from pathlib import Path

# directories
BASE_DIR = Path(__file__).resolve().parent.parent 
FIGURES_DIR = BASE_DIR / "figures"

def ensure_dir (dir_path: str):
    dir_path.mkdir(parents=True, exist_ok=True)

# Python is maybe the worst programming language of all time.
@dataclass
class Paths:
    @dataclass
    class LeukemiaDataset:
        base = BASE_DIR / "data" / "leukemia_dataset"

        train = base / "data_set_ALL_AML_train.csv"
        test = base / "data_set_ALL_AML_independent.csv"
        actual = base / "actual.csv"

    @dataclass
    class PreprocessedDataset:
        base = BASE_DIR / "data" / "preprocessed"

        def ensure_dir():
            ensure_dir(Paths.PreprocessedDataset.base)

        train = base / "train.csv"
        test = base / "test.csv"