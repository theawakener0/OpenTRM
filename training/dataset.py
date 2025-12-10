import torch
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image
import json
from typing import List, Tuple, Dict, Optional
import torchvision.transforms as transforms

class SimpleTokenizer:
    """
    A simple whitespace tokenizer for demonstration.
    In production, use a real tokenizer like HuggingFace Tokenizers.
    """
    def __init__(self, vocab_size: int = 10000):
        self.vocab_size = vocab_size
        self.word2idx = {"<PAD>": 0, "<UNK>": 1, "<SOS>": 2, "<EOS>": 3}
        self.idx2word = {0: "<PAD>", 1: "<UNK>", 2: "<SOS>", 3: "<EOS>"}
        self.count = 4

    def fit(self, texts: List[str]):
        word_counts = {}
        for text in texts:
            for word in text.lower().split():
                word_counts[word] = word_counts.get(word, 0) + 1
        
        # Sort by frequency
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        
        for word, _ in sorted_words:
            if self.count >= self.vocab_size:
                break
            if word not in self.word2idx:
                self.word2idx[word] = self.count
                self.idx2word[self.count] = word
                self.count += 1

    def encode(self, text: str, max_len: int = 64) -> torch.Tensor:
        tokens = [self.word2idx.get(w, 1) for w in text.lower().split()]
        tokens = [2] + tokens + [3] # Add SOS and EOS
        
        # Pad or truncate
        if len(tokens) < max_len:
            tokens = tokens + [0] * (max_len - len(tokens))
        else:
            tokens = tokens[:max_len]
            
        return torch.tensor(tokens, dtype=torch.long)

    def decode(self, tokens: torch.Tensor) -> str:
        words = []
        for t in tokens:
            idx = t.item()
            if idx == 3: # EOS
                break
            if idx not in [0, 2]: # Skip PAD and SOS
                words.append(self.idx2word.get(idx, "<UNK>"))
        return " ".join(words)


class MultimodalInstructionDataset(Dataset):
    """
    Dataset for Multimodal Instruction Tuning.
    Expands (Image, Text) pairs into multiple (Image, Prefix) -> Target examples
    for autoregressive training with the OpenTRM architecture.
    """
    def __init__(
        self, 
        data: List[Dict], 
        tokenizer: SimpleTokenizer, 
        img_size: int = 64,
        max_seq_len: int = 64,
        transform: Optional[transforms.Compose] = None
    ):
        """
        Args:
            data: List of dicts with 'image_path' and 'text' keys.
            tokenizer: Tokenizer instance.
            img_size: Target image size.
            max_seq_len: Maximum sequence length.
            transform: Optional torchvision transforms.
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        
        if transform:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
        # Pre-calculate indices to flatten the dataset
        # Each (image, text) pair generates (len(tokens) - 1) training examples
        self.indices = []
        for i, item in enumerate(self.data):
            # We need to know the length of the tokenized sequence
            # This is a bit slow for huge datasets, but fine for "Tiny" scale
            text = item['text']
            # Rough estimate or actual tokenization
            # For efficiency in this demo, we'll just store the item index
            # and handle the expansion dynamically or just sample one position per epoch
            # To be "Advanced" and correct, let's assume we train on random segments 
            # or we can just return the whole sequence and let the collate_fn handle it?
            # No, the model expects [B, L] input and outputs [B, V] (single vector).
            # So we must feed a specific prefix.
            
            # Strategy: We will return the image and the FULL token sequence.
            # The collate_fn or the training loop will slice it.
            # Actually, to make the DataLoader standard, let's just return the full item
            # and have the training loop pick a random split point or iterate all split points.
            # For simplicity and efficiency, we'll pick a RANDOM split point in __getitem__.
            self.indices.append(i)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Load Image
        try:
            image = Image.open(item['image_path']).convert('RGB')
            image = self.transform(image)
        except Exception as e:
            # Return a dummy image in case of error (for robustness)
            print(f"Error loading image {item.get('image_path')}: {e}")
            image = torch.zeros(3, 64, 64)

        # Tokenize Text
        full_tokens = self.tokenizer.encode(item['text'], max_len=self.max_seq_len)
        
        # Find the actual length (ignoring padding)
        # tokens are [SOS, w1, w2, ..., EOS, PAD, PAD...]
        # We want to predict w1 given SOS, w2 given SOS+w1, etc.
        
        # Get valid length
        valid_len = (full_tokens != 0).sum().item()
        if valid_len < 2:
            # Too short, just return SOS -> EOS
            input_tokens = full_tokens[:1]
            target_token = full_tokens[1]
        else:
            # Pick a random split point k where 1 <= k < valid_len
            # Input: tokens[:k]
            # Target: tokens[k]
            k = torch.randint(1, valid_len, (1,)).item()
            
            input_tokens = full_tokens.clone()
            # Mask out future tokens (set to PAD)
            input_tokens[k:] = 0 
            
            target_token = full_tokens[k]

        # Create mask for input
        mask = (input_tokens != 0).float()
        
        return {
            "image": image,
            "tokens": input_tokens,
            "mask": mask,
            "target": target_token
        }
