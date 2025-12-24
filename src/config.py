from dataclasses import dataclass

@dataclass
class LabelRule:
    bad_max: int = 2
    good_min: int = 4
    drop_neutral: bool = True

@dataclass
class VectorizerConfig:
    ngram_min: int = 1
    ngram_max: int = 2
    min_df: int = 5
    max_df: float = 0.9

@dataclass
class TrainConfig:
    test_size: float = 0.2
    random_state: int = 42
    class_weight: str = "balanced"
    max_iter: int = 400
