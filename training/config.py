from dataclasses import dataclass, field
from typing import Optional, List

@dataclass
class ModelConfig:
    vocab_size: int = 10000
    dim: int = 256
    recursion_steps: int = 8
    img_size: int = 64
    patch_size: int = 8
    max_seq_len: int = 64
    num_heads: int = 4

@dataclass
class TrainingConfig:
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    num_epochs: int = 10
    warmup_steps: int = 1000
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    save_dir: str = "checkpoints"
    log_interval: int = 10
    eval_interval: int = 100
    mixed_precision: bool = True
    device: str = "cuda"
    seed: int = 42

@dataclass
class DataConfig:
    train_path: str = "data/train"
    val_path: str = "data/val"
    # New fields for real data
    dataset_json: str = "data/dataset.json"
    image_dir: str = "data/images"
    use_real_data: bool = False
    num_workers: int = 4
    pin_memory: bool = True
