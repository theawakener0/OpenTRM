import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import os
from tqdm import tqdm
import time
from typing import Optional, Dict, Any
from .config import TrainingConfig

class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        tokenizer: Any = None
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.tokenizer = tokenizer
        
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=config.learning_rate, 
            weight_decay=config.weight_decay
        )
        
        # Learning Rate Scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, 
            T_0=config.warmup_steps, 
            T_mult=2
        )
        
        self.scaler = GradScaler(enabled=config.mixed_precision)
        self.best_val_loss = float('inf')
        
        # Create save directory
        os.makedirs(config.save_dir, exist_ok=True)

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.config.num_epochs}")
        
        for i, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            tokens = batch['tokens'].to(self.device)
            masks = batch['mask'].to(self.device)
            targets = batch['target'].to(self.device)
            
            # Mixed Precision Forward
            with autocast(enabled=self.config.mixed_precision):
                logits = self.model(images, tokens, masks)
                loss = self.criterion(logits, targets)
                loss = loss / self.config.gradient_accumulation_steps
            
            # Backward
            self.scaler.scale(loss).backward()
            
            if (i + 1) % self.config.gradient_accumulation_steps == 0:
                # Clip gradients
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                
                # Step
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                self.scheduler.step()
            
            current_loss = loss.item() * self.config.gradient_accumulation_steps
            total_loss += current_loss
            
            pbar.set_postfix({"loss": f"{current_loss:.4f}", "lr": f"{self.scheduler.get_last_lr()[0]:.6f}"})
            
        return total_loss / len(self.train_loader)

    def evaluate(self) -> float:
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Evaluating"):
                images = batch['image'].to(self.device)
                tokens = batch['tokens'].to(self.device)
                masks = batch['mask'].to(self.device)
                targets = batch['target'].to(self.device)
                
                with autocast(enabled=self.config.mixed_precision):
                    logits = self.model(images, tokens, masks)
                    loss = self.criterion(logits, targets)
                
                total_loss += loss.item()
                
                # Accuracy
                preds = torch.argmax(logits, dim=-1)
                correct += (preds == targets).sum().item()
                total += targets.size(0)
                
        avg_loss = total_loss / len(self.val_loader)
        accuracy = correct / total
        print(f"Validation Loss: {avg_loss:.4f} | Accuracy: {accuracy:.2%}")
        return avg_loss

    def train(self):
        print(f"Starting training on {self.device}...")
        start_time = time.time()
        
        for epoch in range(self.config.num_epochs):
            train_loss = self.train_epoch(epoch)
            val_loss = self.evaluate()
            
            print(f"Epoch {epoch+1} Summary: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint("best_model.pt")
                print("Saved best model!")
            
            # Save regular checkpoint
            self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pt")
            
        total_time = time.time() - start_time
        print(f"Training completed in {total_time/60:.2f} minutes.")

    def save_checkpoint(self, filename: str):
        path = os.path.join(self.config.save_dir, filename)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config,
            'best_val_loss': self.best_val_loss
        }, path)

    def load_checkpoint(self, filename: str):
        path = os.path.join(self.config.save_dir, filename)
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        print(f"Loaded checkpoint from {path}")
