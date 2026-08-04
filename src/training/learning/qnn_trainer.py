import torch
import torch.nn as nn
from torch.utils.data import DataLoader

def train_qnn_model(model: nn.Module, train_loader: DataLoader, test_loader: DataLoader, 
                    epochs: int = 20, lr: float = 0.01):
    """
    Trains a DataDrivenCSPQNN model using PyTorch and evaluates generalization on test set.
    
    Args:
        model: PyTorch nn.Module instance
        train_loader: DataLoader for training set
        test_loader: DataLoader for test set
        epochs: Number of training epochs
        lr: Learning rate for Adam optimizer
        
    Returns:
        history: Dictionary containing train/test loss and accuracy history over epochs
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    
    history = {"train_loss": [], "test_loss": [], "test_acc": []}
    
    print(f"Starting QNN Training for {epochs} epochs (lr={lr})...")
    print("-" * 65)
    
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        
        for features, targets in train_loader:
            optimizer.zero_grad()
            preds = model(features)
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * features.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        # Evaluate on Test Set
        model.eval()
        test_loss = 0.0
        correct_bits = 0
        total_bits = 0
        
        with torch.no_grad():
            for features, targets in test_loader:
                preds = model(features)
                loss = criterion(preds, targets)
                test_loss += loss.item() * features.size(0)
                
                # Binarize predictions at 0.5 threshold
                binary_preds = (preds >= 0.5).float()
                correct_bits += (binary_preds == targets).sum().item()
                total_bits += targets.numel()
                
        test_loss /= len(test_loader.dataset)
        test_acc = correct_bits / total_bits
        
        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:2d}/{epochs:2d} | Train Loss: {train_loss:.4f} | Test Loss: {test_loss:.4f} | Test Bit Acc: {test_acc*100:.2f}%")
            
    print("-" * 65)
    print("QNN Training complete.")
    return history
