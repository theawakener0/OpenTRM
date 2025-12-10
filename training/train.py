import sys
import os
from pathlib import Path
import torch
from torch.utils.data import DataLoader

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from opentrm import create_model
from training.config import ModelConfig, TrainingConfig, DataConfig
from training.dataset import MultimodalInstructionDataset, SimpleTokenizer
from training.trainer import Trainer

def create_dummy_data(num_samples=100):
    """Create dummy image-text pairs for demonstration."""
    data = []
    # Create a dummy images directory if it doesn't exist
    os.makedirs("data/dummy_images", exist_ok=True)
    
    from PIL import Image
    import numpy as np
    
    prompts = [
        "Describe this image.",
        "What is in the picture?",
        "Is there a cat?",
        "What color is the sky?"
    ]
    responses = [
        "A beautiful landscape with mountains.",
        "A cute cat sitting on a sofa.",
        "Yes, there is a black cat.",
        "The sky is clear blue."
    ]
    
    for i in range(num_samples):
        # Create random image
        img_array = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        img_path = f"data/dummy_images/img_{i}.jpg"
        img.save(img_path)
        
        # Create text pair
        text = f"{prompts[i % 4]} {responses[i % 4]}"
        data.append({"image_path": img_path, "text": text})
        
    return data

import argparse
import json

def load_real_data(json_path):
    """Load real data from JSON or JSONL file."""
    if json_path.endswith('.jsonl'):
        data = []
        with open(json_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data.append(json.loads(line))
                except:
                    continue
        return data
    else:
        with open(json_path, 'r') as f:
            data = json.load(f)
        return data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--real', action='store_true', help='Use real data from data/dataset.json')
    parser.add_argument('--dataset_path', type=str, default=None, help='Path to specific dataset JSON')
    args = parser.parse_args()

    # 1. Setup Configuration
    model_config = ModelConfig()
    train_config = TrainingConfig()
    data_config = DataConfig()
    
    # Override dataset path if provided
    if args.dataset_path:
        data_config.dataset_json = args.dataset_path
    
    print("Initializing Advanced Training for OpenTRM...")
    
    # 2. Prepare Tokenizer
    print("Preparing Tokenizer...")
    tokenizer = SimpleTokenizer(vocab_size=model_config.vocab_size)
    
    # 3. Prepare Data
    print("Preparing Data...")
    
    if args.real and os.path.exists(data_config.dataset_json):
        print(f"Loading real data from {data_config.dataset_json}...")
        full_data = load_real_data(data_config.dataset_json)
        
        # Simple split
        split_idx = int(len(full_data) * 0.9)
        train_data = full_data[:split_idx]
        val_data = full_data[split_idx:]
        
        if len(val_data) == 0:
            val_data = train_data # Fallback for very small datasets
            
    else:
        print("Using dummy data (use --real to use real data)...")
        train_data = create_dummy_data(num_samples=100)
        val_data = create_dummy_data(num_samples=20)
    
    # Fit tokenizer on training data
    tokenizer.fit([item['text'] for item in train_data])
    print(f"Vocabulary size: {len(tokenizer.word2idx)}")
    
    train_dataset = MultimodalInstructionDataset(
        train_data, 
        tokenizer, 
        img_size=model_config.img_size,
        max_seq_len=model_config.max_seq_len
    )
    val_dataset = MultimodalInstructionDataset(
        val_data, 
        tokenizer, 
        img_size=model_config.img_size,
        max_seq_len=model_config.max_seq_len
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=train_config.batch_size, 
        shuffle=True, 
        num_workers=0, # Set to 0 for Windows compatibility in simple scripts
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=train_config.batch_size, 
        shuffle=False, 
        num_workers=0
    )
    
    # 4. Create Model
    print("Creating Model...")
    model = create_model(
        vocab_size=model_config.vocab_size,
        dim=model_config.dim,
        T=model_config.recursion_steps,
        img_size=model_config.img_size
    )
    
    # 5. Initialize Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=train_config,
        tokenizer=tokenizer
    )
    
    # 6. Start Training
    trainer.train()
    
    # 7. Demonstration of Generation (Inference)
    print("\nRunning Inference Demo...")
    model.eval()
    device = trainer.device
    
    # Pick a sample
    sample = val_data[0]
    img_path = sample['image_path']
    prompt = "Describe this image." # Start prompt
    
    from PIL import Image
    import torchvision.transforms as transforms
    
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(img_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Autoregressive Generation Loop
    current_text = prompt
    print(f"Prompt: {current_text}")
    print("Generating...", end=" ", flush=True)
    
    for _ in range(20): # Max new tokens
        tokens = tokenizer.encode(current_text, max_len=model_config.max_seq_len)
        tokens_tensor = tokens.unsqueeze(0).to(device)
        mask = (tokens_tensor != 0).float().to(device)
        
        with torch.no_grad():
            logits = model(image_tensor, tokens_tensor, mask)
            next_token_id = torch.argmax(logits, dim=-1).item()
            
        if next_token_id == 3: # EOS
            break
            
        next_word = tokenizer.idx2word.get(next_token_id, "")
        current_text += " " + next_word
        print(next_word, end=" ", flush=True)
        
    print("\n\nFull Generated Text:", current_text)

if __name__ == "__main__":
    main()
