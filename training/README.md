# Advanced Training for OpenTRM

This directory contains advanced training scripts to train OpenTRM as a generative multimodal model (similar to Gemini, ChatGPT, Claude).

## Structure

- `config.py`: Configuration for Model, Training, and Data.
- `dataset.py`: `MultimodalInstructionDataset` for autoregressive training (Image + Prefix -> Next Token).
- `trainer.py`: `Trainer` class with Mixed Precision, Gradient Accumulation, and Learning Rate Scheduling.
- `train.py`: Main entry point to run training.

## Usage

1. **Configure**: Edit `training/config.py` to set your hyperparameters.
2. **Run**:
   ```bash
   python training/train.py
   ```

## Features

- **Autoregressive Training**: Trains the model to generate text token-by-token conditioned on the image.
- **Mixed Precision (AMP)**: Uses FP16 for faster training on GPUs.
- **Gradient Accumulation**: Simulates larger batch sizes.
- **Cosine Annealing Scheduler**: Optimizes learning rate during training.
- **Checkpointing**: Saves best and latest models.

## Custom Data

To use your own data, modify `create_dummy_data` in `train.py` or load your dataset (JSON/CSV) and pass it to `MultimodalInstructionDataset`.
The data format should be a list of dictionaries:
```python
[
    {"image_path": "path/to/img1.jpg", "text": "Describe this image. A cat sitting on a mat."},
    ...
]
```
The dataset class automatically handles splitting the text for next-token prediction.
