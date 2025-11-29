#!/usr/bin/env python3
# - OCTMNIST -> binary (normal=label 3 vs abnormal=others)
# - Hai QNode độc lập (ansatz1 đo Z, ansatz2 đo X) + fusion {gating|concat}
# - Metrics: Acc, ROC-AUC, PR-AUC
# - Classical chạy CUDA nếu có; QNode chạy CPU simulator

import os, gc, time, multiprocessing, warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, average_precision_score
import pandas as pd
from tqdm import tqdm

import pennylane as qml
from pennylane.qnn import TorchLayer
from torchvision import transforms
from medmnist import OCTMNIST

# =========================
# Config & device
# =========================
FUSION_MODE = "gating"      # "gating" | "concat"
RSEED = 42
np.random.seed(RSEED); torch.manual_seed(RSEED)

# Threads (tận dụng tối đa CPU khi không có GPU)
NUM_THREADS = int(os.environ.get('NUM_THREADS', multiprocessing.cpu_count()))
for k in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS","OMP_THREAD_LIMIT"]:
    os.environ[k] = str(NUM_THREADS)
try:
    torch.set_num_threads(NUM_THREADS)
    torch.set_num_interop_threads(NUM_THREADS)
    # Enable TF32 for faster computation if available
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
except Exception:
    pass

# Thiết lập QML backend với Qulacs optimizations
try:
    import pennylane_qulacs
    # Tận dụng Qulacs với các tối ưu
    dev_options = {
        "gpu": torch.cuda.is_available(),  # Dùng GPU nếu có
        "optimization": True,               # Bật compiler optimization
        "use_csingle": True,               # Dùng single precision để tăng tốc
        "boundary_condition": "periodic"    # Tối ưu cho ring topology
    }
    dev_type = "qulacs.simulator"
    print("✅ Using optimized Qulacs backend")
except ImportError:
    dev_type = "default.qubit"
    dev_options = {}
    print("⚠️ For better performance: pip install pennylane-qulacs")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔧 Device: {device} | torch={torch.__version__} | threads={torch.get_num_threads()}/{torch.get_num_interop_threads()}")
print(f"🔧 Quantum backend: {dev_type}")

# =========================
# Hyperparams
# =========================
N_QUBITS   = 6 
N_LAYERS   = 1
BATCH_SIZE = 64
EPOCHS     = 50
LR         = 5e-3
WD         = 2e-3
LABEL_SMOOTH = 0.12

# =========================
# Load OCTMNIST & binarize
# =========================
def load_octmnist_binary(batch_size=32, subset_train=None, subset_val=None, subset_test=None):
    root = os.path.join(os.getcwd(), "octmnist_data")
    os.makedirs(root, exist_ok=True)
    tfm = transforms.Compose([transforms.ToTensor()])

    ds_tr = OCTMNIST(root=root, split="train", download=True, transform=tfm)
    ds_va = OCTMNIST(root=root, split="val",   download=True, transform=tfm)
    ds_te = OCTMNIST(root=root, split="test",  download=True, transform=tfm)

    def to_binary(ds):
        X, y = [], []
        for i in range(len(ds)):
            img, lab = ds[i]            # img:(1,H,W), lab in [0..7]
            bin_lab = 0 if int(lab)==3 else 1  # normal=3 -> 0, abnormal=others -> 1
            X.append(img.numpy())
            y.append(bin_lab)
        X = np.stack(X).astype(np.float32)
        y = np.array(y, dtype=np.int64)
        return torch.tensor(X), torch.tensor(y)

    Xtr, ytr = to_binary(ds_tr)
    Xva, yva = to_binary(ds_va)
    Xte, yte = to_binary(ds_te)

    def subset_tensors(X, y, n=None):
        if n is None or n >= len(X): return X, y
        idx = np.random.choice(len(X), n, replace=False)
        return X[idx], y[idx]

    # ↓ Uncomment 3 dòng dưới để thử nhanh
    # Xtr, ytr = subset_tensors(Xtr, ytr, subset_train or 2000)
    # Xva, yva = subset_tensors(Xva, yva, subset_val   or 1000)
    # Xte, yte = subset_tensors(Xte, yte, subset_test  or 1000)

    # Rút gọn ảnh -> vector đặc trưng (tabular) để feed vào QNN
    # Dùng random projection có seed cố định -> n_features = 64
    def spatial_pool(x, target_dim=128):
        B, C, H, W = x.shape
        x = x.view(B, -1)  # (B, C*H*W)
        torch.manual_seed(RSEED)
        P = torch.randn(x.size(1), target_dim) / np.sqrt(x.size(1))
        return (x @ P).numpy().astype(np.float32)

    Xtr_f = spatial_pool(Xtr)
    Xva_f = spatial_pool(Xva)
    Xte_f = spatial_pool(Xte)

    scaler = RobustScaler()
    Xtr_f = scaler.fit_transform(Xtr_f)
    Xva_f = scaler.transform(Xva_f)
    Xte_f = scaler.transform(Xte_f)

    Xtr_t = torch.tensor(Xtr_f, dtype=torch.float32)
    Xva_t = torch.tensor(Xva_f, dtype=torch.float32)
    Xte_t = torch.tensor(Xte_f, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    yva_t = torch.tensor(yva, dtype=torch.long)
    yte_t = torch.tensor(yte, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(TensorDataset(Xva_t, yva_t), batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(TensorDataset(Xte_t, yte_t), batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader, Xtr_t.shape[1]

train_loader, val_loader, test_loader, N_FEATS = load_octmnist_binary(batch_size=BATCH_SIZE)

# =========================
# Quantum circuit: 2 QNodes độc lập với Qulacs optimization
# =========================
dev = qml.device(dev_type, wires=N_QUBITS, shots=None, **dev_options)

# Enable fast execution mode for Qulacs if available
if hasattr(dev, 'set_execution_mode'):
    dev.set_execution_mode("fast")

def feature_map(inputs):
    # Optimized feature mapping
    # Convert tensor to numpy safely
    if isinstance(inputs, torch.Tensor):
        inputs = inputs.detach().numpy()
    inputs = np.asarray(inputs)
    
    # Map features to rotations
    for i in range(N_QUBITS):
        qml.RX(inputs[i], wires=i)

def ansatz1(weights):
    """Hardware-efficient RY + CZ ansatz với tối ưu layer structure"""
    if isinstance(weights, torch.Tensor):
        weights = weights.detach().numpy()
    weights = np.asarray(weights)
    
    L = weights.shape[0]
    for l in range(L):
        # Layer 1: Even qubits rotation
        for i in range(0, N_QUBITS, 2):
            qml.RY(weights[l, i, 0], wires=i)
        # Layer 1: CZ giữa even-odd pairs
        for i in range(0, N_QUBITS-1, 2):
            qml.CZ(wires=[i, i+1])
            
        # Layer 2: Odd qubits rotation
        for i in range(1, N_QUBITS, 2):
            qml.RY(weights[l, i, 0], wires=i)
        # Layer 2: CZ giữa odd-even pairs
        for i in range(1, N_QUBITS-1, 2):
            qml.CZ(wires=[i, i+1])
        # Ring closure
        qml.CZ(wires=[N_QUBITS-1, 0])

def ansatz2(weights):
    """Hardware-efficient RZ + CNOT ansatz với tối ưu layer structure"""
    if isinstance(weights, torch.Tensor):
        weights = weights.detach().numpy()
    weights = np.asarray(weights)
    
    L = weights.shape[0]
    for l in range(L):
        # Layer 1: Even qubits rotation
        for i in range(0, N_QUBITS, 2):
            qml.RZ(weights[l, i, 0], wires=i)
        # Layer 1: CNOT giữa even-odd pairs
        for i in range(0, N_QUBITS-1, 2):
            qml.CNOT(wires=[i, i+1])
            
        # Layer 2: Odd qubits rotation
        for i in range(1, N_QUBITS, 2):
            qml.RZ(weights[l, i, 0], wires=i)
        # Layer 2: CNOT giữa odd-even pairs
        for i in range(1, N_QUBITS-1, 2):
            qml.CNOT(wires=[i, i+1])
        # Ring closure
        qml.CNOT(wires=[N_QUBITS-1, 0])

# QNode 1: đo Z
def qnode_z(inputs, weights1):
    feature_map(inputs)
    ansatz1(weights1)
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

# QNode 2: đo X
def qnode_x(inputs, weights2):
    feature_map(inputs)
    ansatz2(weights2)
    return [qml.expval(qml.PauliX(i)) for i in range(N_QUBITS)]

# Tối ưu QNode với Qulacs backend
# Khởi tạo QNodes với adjoint differentiation method
q1 = qml.QNode(qnode_z, dev, interface="torch", diff_method="parameter-shift")
q2 = qml.QNode(qnode_x, dev, interface="torch", diff_method="parameter-shift")

# Warm-up và pre-compile circuits nếu được hỗ trợ
try:
    dummy_input = torch.zeros(N_QUBITS)
    dummy_weights = torch.zeros((N_LAYERS, N_QUBITS, 1))
    _ = q1(dummy_input, dummy_weights)
    _ = q2(dummy_input, dummy_weights)
    if hasattr(dev, 'pre_compile'):
        dev.pre_compile()
    print("✅ Circuits pre-compiled successfully")
except Exception as e:
    print(f"⚠️ Circuit pre-compilation skipped: {str(e)}")

wsh1 = {"weights1": (N_LAYERS, N_QUBITS, 1)}
wsh2 = {"weights2": (N_LAYERS, N_QUBITS, 1)}
qnn1 = TorchLayer(q1, wsh1)  # (N_QUBITS,)
qnn2 = TorchLayer(q2, wsh2)  # (N_QUBITS,)

# =========================
# Model (fusion gating/concat)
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
            # First layer: fusion_dim -> 64
            nn.Linear(fusion_dim, 64),
            nn.BatchNorm1d(64),  # BatchNorm phải khớp với output size của Linear layer
            nn.GELU(),
            nn.Dropout(0.5),
            
            # Second layer: 64 -> 32
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),  # BatchNorm khớp với size 32
            nn.GELU(),
            nn.Dropout(0.4),
            
            # Output layer: 32 -> num_classes
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        # x: (B, n_features)
        x_cls = self.classical(x)       # (B, N_QUBITS)
        batch_size = x_cls.shape[0]

        # Tối ưu batch processing với chunk size phù hợp
        CHUNK_SIZE = min(32, batch_size)  # Số mẫu xử lý mỗi lần
        f1_list, f2_list = [], []
        
        # Process quantum circuits theo chunks
        for i in range(0, batch_size, CHUNK_SIZE):
            end_idx = min(i + CHUNK_SIZE, batch_size)
            chunk = x_cls[i:end_idx]
            
            # Parallel processing trong chunk
            chunk_results1 = []
            chunk_results2 = []
            
            # Tối ưu memory cho quantum execution
            for x_i in chunk.detach():  # Detach để tránh grad
                # Thực thi QNode và chuyển kết quả về tensor ngay
                r1 = torch.tensor(self.qnn1(x_i), dtype=torch.float32, requires_grad=True)
                r2 = torch.tensor(self.qnn2(x_i), dtype=torch.float32, requires_grad=True)
                chunk_results1.append(r1)
                chunk_results2.append(r2)
            
            # Stack kết quả của chunk
            f1_list.append(torch.stack(chunk_results1))
            f2_list.append(torch.stack(chunk_results2))
            
            # Clear intermediate results
            del chunk_results1, chunk_results2
            
        # Combine all chunks
        f1 = torch.cat(f1_list, dim=0)  # (B, N_QUBITS)
        f2 = torch.cat(f2_list, dim=0)  # (B, N_QUBITS)

        if self.fusion_mode == "gating":
            gate_logits = self.gate_mlp(x_cls)       # (B,2)
            w = torch.softmax(gate_logits, dim=1)    # (B,2)
            fused = w[:, :1] * f1 + w[:, 1:] * f2    # (B, N_QUBITS)
            z = self.bn(fused)
        else:
            q = torch.cat([f1, f2], dim=1)           # (B, 2*N_QUBITS)
            z = self.bn(q)
        return self.classifier(z)

model = HybridQCNNModel(n_features=N_FEATS, num_classes=2, fusion_mode=FUSION_MODE).to(device)

# =========================
# Optimizer / Loss / Sched
# =========================
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD, amsgrad=True)
loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([1.0,1.0], dtype=torch.float32).to(device),
                              label_smoothing=LABEL_SMOOTH).to(device)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                       factor=0.5, patience=3, min_lr=1e-5)

# =========================
# Train / Eval
# =========================
def format_time(sec):
    m, s = divmod(int(sec), 60); h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else (f"{m}m{s:02d}s" if m else f"{s}s")

def train_epoch(model, loader):
    model.train()
    tot_loss, correct, total = 0.0, 0, 0
    t0 = time.time()
    for xb, yb in tqdm(loader, desc="Batch", leave=False):
        xb, yb = xb.to(device), yb.to(device)
        # Dữ liệu đã là vector features → không cần flatten thêm
        optimizer.zero_grad()
        out = model(xb)  # xb đã là feature vector (từ spatial_pool)
        loss = loss_fn(out, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tot_loss += loss.item()
        pred = out.argmax(1)
        correct += (pred == yb).sum().item()
        total += yb.size(0)
    return tot_loss/len(loader), correct/total, time.time()-t0

@torch.no_grad()
def eval_epoch(model, loader):
    model.eval()
    tot_loss, correct, total = 0.0, 0, 0
    all_probs, all_y = [], []
    for xb, yb in tqdm(loader, desc="Val/Test Batch", leave=False):
        xb, yb = xb.to(device), yb.to(device)
        out = model(xb)
        loss = loss_fn(out, yb)
        tot_loss += loss.item()
        prob = torch.softmax(out, dim=1)[:,1].cpu().numpy()
        all_probs.append(prob)
        all_y.append(yb.cpu().numpy())
        pred = out.argmax(1)
        correct += (pred == yb).sum().item()
        total += yb.size(0)
    probs = np.concatenate(all_probs)
    ys = np.concatenate(all_y)
    acc = correct/total
    try:    roc = roc_auc_score(ys, probs)
    except: roc = float("nan")
    try:    pr  = average_precision_score(ys, probs)
    except: pr  = float("nan")
    return tot_loss/len(loader), acc, roc, pr

# =========================
# Training loop
# =========================
print(f"\n=== Training (fusion='{FUSION_MODE}', 2 QNodes) ===")
best_val_acc, best_state = -1.0, None
history = {"tr_loss": [], "tr_acc": [], "va_loss": [], "va_acc": [], "va_roc": [], "va_pr": []}

for ep in range(1, EPOCHS+1):
    gc.collect()
    print(f"Epoch {ep}/{EPOCHS}")
    tr_loss, tr_acc, tr_t = train_epoch(model, train_loader)
    va_loss, va_acc, va_roc, va_pr = eval_epoch(model, val_loader)
    scheduler.step(va_loss)
    history["tr_loss"].append(tr_loss); history["tr_acc"].append(tr_acc)
    history["va_loss"].append(va_loss); history["va_acc"].append(va_acc)
    history["va_roc"].append(va_roc);   history["va_pr"].append(va_pr)
    print(f"[Ep {ep:02d}] tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
          f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} ROC-AUC={va_roc:.4f} PR-AUC={va_pr:.4f} | t={format_time(tr_t)}")
    if va_acc > best_val_acc + 1e-6:
        best_val_acc = va_acc
        best_state = {k:v.cpu() for k,v in model.state_dict().items()}

# =========================
# Test & save
# =========================
if best_state is not None:
    model.load_state_dict(best_state)
te_loss, te_acc, te_roc, te_pr = eval_epoch(model, test_loader)
print("\n=== Test metrics ===")
print(f"Acc={te_acc:.4f} | Loss={te_loss:.4f} | ROC-AUC={te_roc:.4f} | PR-AUC={te_pr:.4f}")

pd.DataFrame(history).to_csv(f"history_octmnist_{FUSION_MODE}.csv", index=False)
torch.save({"state_dict": model.state_dict(), "fusion": FUSION_MODE}, f"model_octmnist_{FUSION_MODE}.pth")

print("Saved: history & checkpoint.")

# Vẽ đồ thị hội tụ
import pandas as pd
import matplotlib.pyplot as plt
hist_path = f"history_octmnist_{FUSION_MODE}.csv"
try:
    hist = pd.read_csv(hist_path)
    plt.figure(figsize=(6,4))
    plt.plot(hist.tr_loss, label="Train Loss")
    plt.plot(hist.va_loss, label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.legend(); plt.title("Loss Curve")
    plt.show()

    plt.figure(figsize=(6,4))
    plt.plot(hist.tr_acc, label="Train Acc")
    plt.plot(hist.va_acc, label="Val Acc")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy")
    plt.legend(); plt.title("Accuracy Curve")
    plt.show()

    if 'va_roc' in hist.columns:
        plt.figure(figsize=(6,4))
        plt.plot(hist.va_roc, label="Val ROC-AUC")
        plt.xlabel("Epoch"); plt.ylabel("ROC-AUC")
        plt.legend(); plt.title("ROC-AUC Curve")
        plt.show()

    if 'va_pr' in hist.columns:
        plt.figure(figsize=(6,4))
        plt.plot(hist.va_pr, label="Val PR-AUC")
        plt.xlabel("Epoch"); plt.ylabel("PR-AUC")
        plt.legend(); plt.title("PR-AUC Curve")
        plt.show()
except Exception as e:
    print(f"Không thể vẽ đồ thị: {e}")
