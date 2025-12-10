# Training Guide

This guide covers training OpenTRM models from scratch.

## Prerequisites

- PyTorch 1.9+
- GPU recommended (but CPU training is possible)
- Training data: paired (image, text, label) samples

## Basic Training Loop

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from opentrm import create_model

# Configuration
vocab_size = 10000
batch_size = 32
learning_rate = 1e-4
num_epochs = 10

# Create model
model = create_model(vocab_size=vocab_size)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=learning_rate)

# Training loop
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    
    for batch in train_loader:
        images = batch['image'].to(device)
        tokens = batch['tokens'].to(device)
        masks = batch['mask'].to(device)
        labels = batch['label'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(images, tokens, masks)
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")
```

## Dataset Preparation

### Custom Dataset Class

```python
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms

class MultimodalDataset(Dataset):
    def __init__(self, data_path, tokenizer, img_size=64):
        self.data = self.load_data(data_path)
        self.tokenizer = tokenizer
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    def load_data(self, path):
        # Implement your data loading logic
        # Return list of {'image_path', 'text', 'label'}
        pass
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Load and transform image
        image = Image.open(item['image_path']).convert('RGB')
        image = self.transform(image)
        
        # Tokenize text
        tokens = self.tokenizer.encode(item['text'])
        tokens = torch.tensor(tokens[:64])  # Truncate to max_seq_len
        
        # Create attention mask
        mask = torch.ones(len(tokens))
        
        # Pad if needed
        if len(tokens) < 64:
            pad_len = 64 - len(tokens)
            tokens = torch.cat([tokens, torch.zeros(pad_len, dtype=torch.long)])
            mask = torch.cat([mask, torch.zeros(pad_len)])
        
        return {
            'image': image,
            'tokens': tokens,
            'mask': mask,
            'label': item['label']
        }
```

### Simple Tokenizer

```python
class SimpleTokenizer:
    def __init__(self, vocab_size=10000):
        self.vocab_size = vocab_size
        self.word2idx = {'<pad>': 0, '<unk>': 1, '<bos>': 2, '<eos>': 3}
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.next_idx = 4
    
    def build_vocab(self, texts):
        """Build vocabulary from texts."""
        word_freq = {}
        for text in texts:
            for word in text.lower().split():
                word_freq[word] = word_freq.get(word, 0) + 1
        
        # Sort by frequency and take top vocab_size - 4
        sorted_words = sorted(word_freq.items(), key=lambda x: -x[1])
        for word, _ in sorted_words[:self.vocab_size - 4]:
            if word not in self.word2idx:
                self.word2idx[word] = self.next_idx
                self.idx2word[self.next_idx] = word
                self.next_idx += 1
    
    def encode(self, text):
        """Convert text to token IDs."""
        tokens = [self.word2idx.get(w, 1) for w in text.lower().split()]
        return [2] + tokens + [3]  # Add BOS and EOS
    
    def decode(self, tokens):
        """Convert token IDs to text."""
        return ' '.join(self.idx2word.get(t, '<unk>') for t in tokens)
```

## Advanced Training

### Learning Rate Scheduling

```python
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR

# Cosine annealing
scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)

# Or OneCycle (often works better)
scheduler = OneCycleLR(
    optimizer,
    max_lr=learning_rate,
    epochs=num_epochs,
    steps_per_epoch=len(train_loader)
)

# In training loop
for epoch in range(num_epochs):
    for batch in train_loader:
        # ... forward and backward ...
        scheduler.step()  # For OneCycle, step per batch
    
    # scheduler.step()  # For CosineAnnealing, step per epoch
```

### Gradient Clipping

```python
# Clip gradients to prevent explosion
max_grad_norm = 1.0

for batch in train_loader:
    optimizer.zero_grad()
    logits = model(images, tokens, masks)
    loss = criterion(logits, labels)
    loss.backward()
    
    # Clip gradients
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    
    optimizer.step()
```

### Mixed Precision Training

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for batch in train_loader:
    optimizer.zero_grad()
    
    # Mixed precision forward pass
    with autocast():
        logits = model(images, tokens, masks)
        loss = criterion(logits, labels)
    
    # Scaled backward pass
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

### Gradient Checkpointing

For training on memory-constrained devices:

```python
from torch.utils.checkpoint import checkpoint

class MemoryEfficientVisionEncoder(VisionEncoder):
    def forward(self, x):
        x = self.patch_embed(x)
        
        for block in self.blocks:
            # Checkpoint each block
            x = checkpoint(block, x)
        
        x = self.norm(x)
        return x.mean(dim=1)
```

## Validation

```python
def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            tokens = batch['tokens'].to(device)
            masks = batch['mask'].to(device)
            labels = batch['label'].to(device)
            
            logits = model(images, tokens, masks)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            predictions = logits.argmax(dim=-1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    
    avg_loss = total_loss / len(val_loader)
    accuracy = correct / total
    
    return avg_loss, accuracy
```

## Checkpointing

```python
def save_checkpoint(model, optimizer, epoch, loss, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'config': {
            'vocab_size': model.vocab_size,
            'dim': model.dim,
            'T': model.T,
        }
    }, path)

def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device)
    
    model = MultiModalTRM(**checkpoint['config'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    optimizer = optim.AdamW(model.parameters())
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return model, optimizer, checkpoint['epoch']
```

## Complete Training Script

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

from opentrm import create_model

def train(config):
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on {device}")
    
    # Model
    model = create_model(
        vocab_size=config['vocab_size'],
        dim=config['dim'],
        T=config['T']
    ).to(device)
    
    # Data
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=4
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        num_workers=4
    )
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay']
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config['epochs'])
    scaler = GradScaler()
    
    best_val_loss = float('inf')
    
    for epoch in range(config['epochs']):
        # Train
        model.train()
        train_loss = 0
        
        for batch in train_loader:
            images = batch['image'].to(device)
            tokens = batch['tokens'].to(device)
            masks = batch['mask'].to(device)
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            
            with autocast():
                logits = model(images, tokens, masks)
                loss = criterion(logits, labels)
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
        
        scheduler.step()
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        print(f"Epoch {epoch+1}/{config['epochs']}")
        print(f"  Train Loss: {train_loss/len(train_loader):.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch, val_loss, 'best_model.pt')
            print("  Saved best model!")
    
    return model

# Configuration
config = {
    'vocab_size': 10000,
    'dim': 256,
    'T': 8,
    'batch_size': 32,
    'lr': 1e-4,
    'weight_decay': 0.01,
    'epochs': 50,
}

# Train
model = train(config)
```

## Tips for Better Training

1. **Start small**: Begin with tiny model (D=128, T=4) to verify pipeline
2. **Monitor gradients**: Watch for NaN or exploding gradients
3. **Use validation**: Don't rely solely on training loss
4. **Save checkpoints**: Save regularly in case of crashes
5. **Experiment with T**: Different tasks may benefit from different recursion depths
6. **Augmentation**: Use image augmentation for better generalization
7. **Early stopping**: Stop when validation loss stops improving
