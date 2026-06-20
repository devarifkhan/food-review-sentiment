from dataclasses import dataclass, field
from typing import Dict


@dataclass
class Config:
    model_name: str = "distilbert-base-uncased"
    num_labels: int = 3          # 0=negative  1=neutral  2=positive
    max_length: int = 128
    batch_size: int = 16
    num_epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    output_dir: str = "./saved_model"
    random_seed: int = 42

    label2id: Dict[str, int] = field(default_factory=lambda: {
        "negative": 0, "neutral": 1, "positive": 2
    })
    id2label: Dict[int, str] = field(default_factory=lambda: {
        0: "negative", 1: "neutral", 2: "positive"
    })
