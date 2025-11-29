#!/usr/bin/env python3
# Test script for Classical CNN model
# Independent testing with benchmark metrics and CSV output

import os
import sys
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score, classification_report, confusion_matrix
from torchvision import transforms
from medmnist import OCTMNIST

# =========================
# Model Architecture (copy from cnn_classical.py)
# =========================
class ModernCNN(nn.Module):
    def __init__(self, input_shape, num_classes=2, dropout_rate=0.3):
        super().__init__()
        C, H, W = input_shape
        
        # Feature extraction
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(C, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.flatten_size = 128 * 4 * 4
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.flatten_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(128, num_classes)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.adaptive_pool(x)
        x = self.classifier(x)
        return x

# =========================
# Data Loading Function
# =========================
def load_octmnist_test_data(batch_size=64):
    root = os.path.join(os.getcwd(), "octmnist_data")
    os.makedirs(root, exist_ok=True)
    
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    ds_te = OCTMNIST(root=root, split="test", download=True, transform=tfm)
    
    def to_binary(ds):
        X, y = [], []
        for i in range(len(ds)):
            img, lab = ds[i]
            bin_lab = 0 if int(lab)==3 else 1  # normal=3 -> 0, abnormal=others -> 1
            X.append(img.numpy())
            y.append(bin_lab)
        X = np.stack(X).astype(np.float32)
        y = np.array(y, dtype=np.int64)
        return torch.tensor(X), torch.tensor(y)
    
    Xte, yte = to_binary(ds_te)
    test_loader = DataLoader(TensorDataset(Xte, yte), batch_size=batch_size, shuffle=False, num_workers=0)
    return test_loader, Xte.shape[1:]

# =========================
# Model Testing Function
# =========================
def test_model(model, test_loader, device):
    model.eval()
    all_preds, all_probs, all_labels = [], [], []
    
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            outputs = model(xb)
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            preds = outputs.argmax(1).cpu().numpy()
            labels = yb.numpy()
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels)
    
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)

# =========================
# Benchmark Metrics
# =========================
def calculate_metrics(y_true, y_pred, y_prob):
    accuracy = accuracy_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    
    print(f"=== CNN Model Test Results ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Normal', 'Abnormal']))
    print(f"\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    
    return accuracy, roc_auc, pr_auc

# =========================
# Main Testing Function
# =========================
def main():
    # Configuration
    CHECKPOINT_PATH = "E:/DA2/model_octmnist_classical_cnn.pth"
    OUTPUT_PATH = "E:/DA2/cnn_test_results.csv"
    BATCH_SIZE = 64
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load test data
    print("Loading test data...")
    test_loader, input_shape = load_octmnist_test_data(batch_size=BATCH_SIZE)
    print(f"Test data loaded. Input shape: {input_shape}")
    
    # Create and load model
    print("Loading model...")
    model = ModernCNN(input_shape=input_shape, num_classes=2, dropout_rate=0.3).to(device)
    
    try:
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint["state_dict"])
        print("Model loaded successfully.")
    except FileNotFoundError:
        print(f"Checkpoint not found at {CHECKPOINT_PATH}")
        return
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return
    
    # Test model
    print("Testing model...")
    y_true, y_pred, y_prob = test_model(model, test_loader, device)
    
    # Calculate metrics
    accuracy, roc_auc, pr_auc = calculate_metrics(y_true, y_pred, y_prob)
    
    # Save results to CSV
    results_df = pd.DataFrame({
        'Sample_ID': range(len(y_true)),
        'Ground_Truth': y_true,
        'Predicted_Label': y_pred,
        'Probability_Abnormal': y_prob,
        'Correct_Prediction': (y_true == y_pred)
    })
    
    # Add summary metrics as the first row
    summary_row = pd.DataFrame({
        'Sample_ID': ['METRICS'],
        'Ground_Truth': [f'Accuracy: {accuracy:.4f}'],
        'Predicted_Label': [f'ROC-AUC: {roc_auc:.4f}'],
        'Probability_Abnormal': [f'PR-AUC: {pr_auc:.4f}'],
        'Correct_Prediction': [f'Total: {len(y_true)}']
    })
    
    final_results = pd.concat([summary_row, results_df], ignore_index=True)
    final_results.to_csv(OUTPUT_PATH, index=False)
    print(f"\nResults saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()


