#!/usr/bin/env python3
# Test script for QCNN model
# Independent testing with benchmark metrics and CSV output

import os
import sys
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score, classification_report, confusion_matrix
from torchvision import transforms
from medmnist import OCTMNIST
import pennylane as qml
from pennylane.qnn import TorchLayer

# =========================
# Quantum Circuit Setup
# =========================
N_QUBITS = 6
N_LAYERS = 1
FUSION_MODE = "gating"

# Setup quantum device
try:
    import pennylane_qulacs
    dev_type = "qulacs.simulator"
    dev_options = {
        "gpu": torch.cuda.is_available(),
        "optimization": True,
        "use_csingle": True,
        "boundary_condition": "periodic"
    }
except ImportError:
    dev_type = "default.qubit"
    dev_options = {}

dev = qml.device(dev_type, wires=N_QUBITS, shots=None, **dev_options)

def feature_map(inputs):
    if isinstance(inputs, torch.Tensor):
        inputs = inputs.detach().numpy()
    inputs = np.asarray(inputs)
    for i in range(N_QUBITS):
        qml.RX(inputs[i], wires=i)

def ansatz1(weights):
    if isinstance(weights, torch.Tensor):
        weights = weights.detach().numpy()
    weights = np.asarray(weights)
    L = weights.shape[0]
    for l in range(L):
        for i in range(0, N_QUBITS, 2):
            qml.RY(weights[l, i, 0], wires=i)
        for i in range(0, N_QUBITS-1, 2):
            qml.CZ(wires=[i, i+1])
        for i in range(1, N_QUBITS, 2):
            qml.RY(weights[l, i, 0], wires=i)
        for i in range(1, N_QUBITS-1, 2):
            qml.CZ(wires=[i, i+1])
        qml.CZ(wires=[N_QUBITS-1, 0])

def ansatz2(weights):
    if isinstance(weights, torch.Tensor):
        weights = weights.detach().numpy()
    weights = np.asarray(weights)
    L = weights.shape[0]
    for l in range(L):
        for i in range(0, N_QUBITS, 2):
            qml.RZ(weights[l, i, 0], wires=i)
        for i in range(0, N_QUBITS-1, 2):
            qml.CNOT(wires=[i, i+1])
        for i in range(1, N_QUBITS, 2):
            qml.RZ(weights[l, i, 0], wires=i)
        for i in range(1, N_QUBITS-1, 2):
            qml.CNOT(wires=[i, i+1])
        qml.CNOT(wires=[N_QUBITS-1, 0])

def qnode_z(inputs, weights1):
    feature_map(inputs)
    ansatz1(weights1)
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

def qnode_x(inputs, weights2):
    feature_map(inputs)
    ansatz2(weights2)
    return [qml.expval(qml.PauliX(i)) for i in range(N_QUBITS)]

q1 = qml.QNode(qnode_z, dev, interface="torch", diff_method="parameter-shift")
q2 = qml.QNode(qnode_x, dev, interface="torch", diff_method="parameter-shift")

wsh1 = {"weights1": (N_LAYERS, N_QUBITS, 1)}
wsh2 = {"weights2": (N_LAYERS, N_QUBITS, 1)}
qnn1 = TorchLayer(q1, wsh1)
qnn2 = TorchLayer(q2, wsh2)

# =========================
# Model Architecture
# =========================
class HybridQCNNModel(nn.Module):
    def __init__(self, n_features, num_classes, fusion_mode="concat"):
        super().__init__()
        self.fusion_mode = fusion_mode
        self.classical = nn.Sequential(
            nn.Linear(n_features, N_QUBITS),
            nn.BatchNorm1d(N_QUBITS),
            nn.GELU(),
        )
        self.qnn1 = qnn1
        self.qnn2 = qnn2

        if self.fusion_mode == "gating":
            self.gate_mlp = nn.Sequential(
                nn.Linear(N_QUBITS, 32),
                nn.GELU(),
                nn.Linear(32, 2)
            )
            fusion_dim = N_QUBITS
            self.bn = nn.BatchNorm1d(fusion_dim)
        else:
            fusion_dim = 2 * N_QUBITS
            self.bn = nn.BatchNorm1d(fusion_dim)

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x_cls = self.classical(x)
        batch_size = x_cls.shape[0]

        CHUNK_SIZE = min(32, batch_size)
        f1_list, f2_list = [], []
        
        for i in range(0, batch_size, CHUNK_SIZE):
            end_idx = min(i + CHUNK_SIZE, batch_size)
            chunk = x_cls[i:end_idx]
            
            chunk_results1 = []
            chunk_results2 = []
            
            for x_i in chunk.detach():
                r1 = torch.tensor(self.qnn1(x_i), dtype=torch.float32, requires_grad=True)
                r2 = torch.tensor(self.qnn2(x_i), dtype=torch.float32, requires_grad=True)
                chunk_results1.append(r1)
                chunk_results2.append(r2)
            
            f1_list.append(torch.stack(chunk_results1))
            f2_list.append(torch.stack(chunk_results2))
            
            del chunk_results1, chunk_results2
            
        f1 = torch.cat(f1_list, dim=0)
        f2 = torch.cat(f2_list, dim=0)

        if self.fusion_mode == "gating":
            gate_logits = self.gate_mlp(x_cls)
            w = torch.softmax(gate_logits, dim=1)
            fused = w[:, :1] * f1 + w[:, 1:] * f2
            z = self.bn(fused)
        else:
            q = torch.cat([f1, f2], dim=1)
            z = self.bn(q)
        return self.classifier(z)

# =========================
# Data Loading Function
# =========================
def load_octmnist_test_data(batch_size=64):
    root = os.path.join(os.getcwd(), "octmnist_data")
    os.makedirs(root, exist_ok=True)
    tfm = transforms.Compose([transforms.ToTensor()])

    ds_te = OCTMNIST(root=root, split="test", download=True, transform=tfm)

    def to_binary(ds):
        X, y = [], []
        for i in range(len(ds)):
            img, lab = ds[i]
            bin_lab = 0 if int(lab)==3 else 1
            X.append(img.numpy())
            y.append(bin_lab)
        X = np.stack(X).astype(np.float32)
        y = np.array(y, dtype=np.int64)
        return torch.tensor(X), torch.tensor(y)

    Xte, yte = to_binary(ds_te)

    # Spatial pooling
    def spatial_pool(x, target_dim=128):
        B, C, H, W = x.shape
        x = x.view(B, -1)
        torch.manual_seed(42)
        P = torch.randn(x.size(1), target_dim) / np.sqrt(x.size(1))
        return (x @ P).numpy().astype(np.float32)

    Xte_f = spatial_pool(Xte)
    
    scaler = RobustScaler()
    Xte_f = scaler.fit_transform(Xte_f)
    
    Xte_t = torch.tensor(Xte_f, dtype=torch.float32)
    yte_t = torch.tensor(yte, dtype=torch.long)

    test_loader = DataLoader(TensorDataset(Xte_t, yte_t), batch_size=batch_size, shuffle=False, num_workers=0)
    return test_loader, Xte_t.shape[1]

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
    
    print(f"=== QCNN Model Test Results ===")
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
    CHECKPOINT_PATH = "E:/DA2/model_octmnist_gating.pth"
    OUTPUT_PATH = "E:/DA2/qcnn_test_results.csv"
    BATCH_SIZE = 64
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load test data
    print("Loading test data...")
    test_loader, n_features = load_octmnist_test_data(batch_size=BATCH_SIZE)
    print(f"Test data loaded. Features: {n_features}")
    
    # Create and load model
    print("Loading model...")
    model = HybridQCNNModel(n_features=n_features, num_classes=2, fusion_mode=FUSION_MODE).to(device)
    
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


