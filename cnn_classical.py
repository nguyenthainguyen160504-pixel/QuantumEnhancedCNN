#!/usr/bin/env python3
# - OCTMNIST -> binary (normal=label 3 vs abnormal=others)
# - Classical CNN với các tối ưu hiện đại
# - Metrics: Acc, ROC-AUC, PR-AUC
# - So sánh performance với quantum approach

import os, gc, time, multiprocessing, warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, average_precision_score
import pandas as pd
from tqdm import tqdm

from torchvision import transforms
from medmnist import OCTMNIST

# =========================
# Config & device
# =========================
RSEED = 42
np.random.seed(RSEED); torch.manual_seed(RSEED)

# Threads optimization
NUM_THREADS = int(os.environ.get('NUM_THREADS', multiprocessing.cpu_count()))
for k in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS","OMP_THREAD_LIMIT"]:
    os.environ[k] = str(NUM_THREADS)
try:
    torch.set_num_threads(NUM_THREADS)
    torch.set_num_interop_threads(NUM_THREADS)
    # Enable TF32 for faster computation if available
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True  # Optimize for consistent input sizes
except Exception:
    pass

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" Device: {device} | torch={torch.__version__} | threads={torch.get_num_threads()}/{torch.get_num_interop_threads()}")

# =========================
# Hyperparams
# =========================
BATCH_SIZE = 64
EPOCHS     = 50
LR         = 1e-3
WD         = 1e-4
LABEL_SMOOTH = 0.1
DROPOUT_RATE = 0.3

# =========================
# Load OCTMNIST & binarize (giữ nguyên ảnh, không spatial pooling)
# =========================
def load_octmnist_binary_images(batch_size=32, subset_train=None, subset_val=None, subset_test=None):
    root = os.path.join(os.getcwd(), "octmnist_data")
    os.makedirs(root, exist_ok=True)
    
    # Data augmentation cho training
    train_tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomRotation(10),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.Normalize(mean=[0.5], std=[0.5])  # Normalize to [-1, 1]
    ])
    
    # Simple transform cho validation/test
    test_tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    ds_tr = OCTMNIST(root=root, split="train", download=True, transform=train_tfm)
    ds_va = OCTMNIST(root=root, split="val",   download=True, transform=test_tfm)
    ds_te = OCTMNIST(root=root, split="test",  download=True, transform=test_tfm)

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

    #  Uncomment 3 dòng dưới để thử nhanh
    # Xtr, ytr = subset_tensors(Xtr, ytr, subset_train or 2000)
    # Xva, yva = subset_tensors(Xva, yva, subset_val   or 1000)
    # Xte, yte = subset_tensors(Xte, yte, subset_test  or 1000)

    print(f" Dataset sizes: Train={len(Xtr)}, Val={len(Xva)}, Test={len(Xte)}")
    print(f" Image shape: {Xtr.shape[1:]}")
    print(f" Class distribution - Train: {np.bincount(ytr.numpy())}, Val: {np.bincount(yva.numpy())}")

    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(TensorDataset(Xva, yva), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    test_loader  = DataLoader(TensorDataset(Xte, yte), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    
    return train_loader, val_loader, test_loader, Xtr.shape[1:]

if __name__ == '__main__':
    # Wrap main code to avoid multiprocessing issues on Windows
    multiprocessing.freeze_support()
    
    train_loader, val_loader, test_loader, input_shape = load_octmnist_binary_images(batch_size=BATCH_SIZE)

    # =========================
    # Classical CNN Model with modern optimizations
    # =========================
    class ModernCNN(nn.Module):
        def __init__(self, input_shape, num_classes=2, dropout_rate=0.3):
            super().__init__()
            C, H, W = input_shape
            
            # Feature extraction với residual connections
            self.conv_block1 = nn.Sequential(
                nn.Conv2d(C, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2)  # H/2, W/2
            )
            
            self.conv_block2 = nn.Sequential(
                nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2)  # H/4, W/4
            )
            
            self.conv_block3 = nn.Sequential(
                nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2)  # H/8, W/8
            )
            
            # Adaptive pooling để handle different input sizes
            self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
            
            # Calculate flattened size after adaptive pooling
            self.flatten_size = 128 * 4 * 4  # 128 channels * 4 * 4
            
            # Classifier với dropout và batch norm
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
            
            # Weight initialization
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
            # Feature extraction
            x = self.conv_block1(x)
            x = self.conv_block2(x)
            x = self.conv_block3(x)
            
            # Adaptive pooling
            x = self.adaptive_pool(x)
            
            # Classification
            x = self.classifier(x)
            return x

    model = ModernCNN(input_shape=input_shape, num_classes=2, dropout_rate=DROPOUT_RATE).to(device)

    # Model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f" Model: {total_params:,} total params, {trainable_params:,} trainable")

    # =========================
    # Optimizer / Loss / Scheduler với modern techniques
    # =========================
    # Class weights để handle imbalanced data
    y_train = torch.cat([y for _, y in train_loader]).numpy()
    class_counts = np.bincount(y_train)
    class_weights = torch.tensor([1.0/count for count in class_counts], dtype=torch.float32).to(device)
    class_weights = class_weights / class_weights.sum() * len(class_counts)  # Normalize

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD, 
                                 betas=(0.9, 0.999), eps=1e-8, amsgrad=True)

    loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTH).to(device)

    # Learning rate scheduler với warmup
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, epochs=EPOCHS, 
        steps_per_epoch=len(train_loader),
        pct_start=0.1,  # 10% warmup
        div_factor=10,  # initial_lr = max_lr/div_factor
        final_div_factor=100  # final_lr = initial_lr/final_div_factor
    )

    # =========================
    # Training utilities
    # =========================
    def format_time(sec):
        m, s = divmod(int(sec), 60); h, m = divmod(m, 60)
        return f"{h}h{m:02d}m{s:02d}s" if h else (f"{m}m{s:02d}s" if m else f"{s}s")

    def train_epoch(model, loader, optimizer, loss_fn, scheduler=None):
        model.train()
        tot_loss, correct, total = 0.0, 0, 0
        t0 = time.time()
        
        for xb, yb in tqdm(loader, desc="Training", leave=False):
            xb, yb = xb.to(device, non_blocking=False), yb.to(device, non_blocking=False)
            
            optimizer.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            
            tot_loss += loss.item()
            pred = out.argmax(1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
        
        return tot_loss/len(loader), correct/total, time.time()-t0

    @torch.no_grad()
    def eval_epoch(model, loader, loss_fn):
        model.eval()
        tot_loss, correct, total = 0.0, 0, 0
        all_probs, all_y = [], []
        
        for xb, yb in tqdm(loader, desc="Evaluating", leave=False):
            xb, yb = xb.to(device, non_blocking=False), yb.to(device, non_blocking=False)
            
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
    # Training loop với early stopping
    # =========================
    print(f"\n=== Training Classical CNN ===")
    print(f" Optimizer: AdamW | LR: {LR} | WD: {WD} | Scheduler: OneCycleLR")
    print(f" Loss: CrossEntropyLoss (class_weights, label_smoothing={LABEL_SMOOTH})")

    best_val_acc, best_state = -1.0, None
    patience, no_improve_count = 7, 0
    history = {"tr_loss": [], "tr_acc": [], "va_loss": [], "va_acc": [], "va_roc": [], "va_pr": [], "lr": []}

    for ep in range(1, EPOCHS+1):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        print(f"Epoch {ep}/{EPOCHS}")
        
        # Training
        tr_loss, tr_acc, tr_t = train_epoch(model, train_loader, optimizer, loss_fn, scheduler)
        
        # Validation
        va_loss, va_acc, va_roc, va_pr = eval_epoch(model, val_loader, loss_fn)
        
        # Learning rate tracking
        current_lr = optimizer.param_groups[0]['lr']
        
        # Update history
        history["tr_loss"].append(tr_loss); history["tr_acc"].append(tr_acc)
        history["va_loss"].append(va_loss); history["va_acc"].append(va_acc)
        history["va_roc"].append(va_roc);   history["va_pr"].append(va_pr)
        history["lr"].append(current_lr)
        
        print(f"[Ep {ep:02d}] tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | val_loss={va_loss:.4f} val_acc={va_acc:.4f} ROC-AUC={va_roc:.4f} PR-AUC={va_pr:.4f} | lr={current_lr:.2e} | t={format_time(tr_t)}")
        
        # Early stopping và best model saving
        if va_acc > best_val_acc + 1e-6:
            best_val_acc = va_acc
            best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
            no_improve_count = 0
            print(f" New best model saved (val_acc={best_val_acc:.4f})")
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                print(f" Early stopping at epoch {ep} (no improvement for {patience} epochs)")
                break

    # =========================
    # Test evaluation
    # =========================
    if best_state is not None:
        model.load_state_dict(best_state)
        print(" Loaded best model for testing")

    te_loss, te_acc, te_roc, te_pr = eval_epoch(model, test_loader, loss_fn)
    print("\n=== Test metrics ===")
    print(f"Acc={te_acc:.4f} | Loss={te_loss:.4f} | ROC-AUC={te_roc:.4f} | PR-AUC={te_pr:.4f}")

    # =========================
    # Save results
    # =========================
    pd.DataFrame(history).to_csv("history_octmnist_classical_cnn.csv", index=False)
    torch.save({
        "state_dict": model.state_dict(), 
        "model_config": {
            "input_shape": input_shape,
            "num_classes": 2,
            "dropout_rate": DROPOUT_RATE
        },
        "hyperparams": {
            "lr": LR, "wd": WD, "batch_size": BATCH_SIZE,
            "epochs": EPOCHS, "label_smooth": LABEL_SMOOTH
        },
        "test_metrics": {
            "acc": te_acc, "loss": te_loss, 
            "roc_auc": te_roc, "pr_auc": te_pr
        }
    }, "model_octmnist_classical_cnn.pth")

    print("Saved: history & checkpoint.")

    # =========================
    # Visualization
    # =========================
    import matplotlib.pyplot as plt

    try:
        hist = pd.DataFrame(history)
        
        # Loss curve
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 3, 1)
        plt.plot(hist.tr_loss, label="Train Loss", alpha=0.8)
        plt.plot(hist.va_loss, label="Val Loss", alpha=0.8)
        plt.xlabel("Epoch"); plt.ylabel("Loss")
        plt.legend(); plt.title("Loss Curve")
        plt.grid(True, alpha=0.3)
        
        # Accuracy curve
        plt.subplot(1, 3, 2)
        plt.plot(hist.tr_acc, label="Train Acc", alpha=0.8)
        plt.plot(hist.va_acc, label="Val Acc", alpha=0.8)
        plt.xlabel("Epoch"); plt.ylabel("Accuracy")
        plt.legend(); plt.title("Accuracy Curve")
        plt.grid(True, alpha=0.3)
        
        # ROC-AUC curve
        plt.subplot(1, 3, 3)
        plt.plot(hist.va_roc, label="Val ROC-AUC", alpha=0.8, color='green')
        plt.plot(hist.va_pr, label="Val PR-AUC", alpha=0.8, color='orange')
        plt.xlabel("Epoch"); plt.ylabel("AUC Score")
        plt.legend(); plt.title("AUC Curves")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Learning rate curve
        plt.figure(figsize=(8, 4))
        plt.plot(hist.lr, alpha=0.8)
        plt.xlabel("Epoch"); plt.ylabel("Learning Rate")
        plt.title("Learning Rate Schedule")
        plt.yscale('log')
        plt.grid(True, alpha=0.3)
        plt.show()
        
    except Exception as e:
        print(f"Không thể vẽ đồ thị: {e}")

    print(f"\n Final Results:")
    print(f"   Best Val Acc: {best_val_acc:.4f}")
    print(f"   Test Acc: {te_acc:.4f}")
    print(f"   Test ROC-AUC: {te_roc:.4f}")
    print(f"   Test PR-AUC: {te_pr:.4f}")
