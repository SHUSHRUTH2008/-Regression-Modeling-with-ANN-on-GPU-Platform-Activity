## AIM:
# Taxi Fare Prediction with a GPU-Accelerated Regression ANN Goal: Build and train a regression Artificial Neural Network (PyTorch) on the Taxi dataset to predict fare amount, run it on a GPU, and analyze how the GPU affects training speed.
# Before running: Runtime → Change runtime type → T4 GPU (or any GPU), then Runtime → Run all.

## PROCEDURE:

# 1.Setup and GPU check.
# 2.Load and explore the data.
# 3.Feature engineering and preprocessing
# 4.ANN model definition
# 5.Training on GPU
# 6.Evaluation (MAE, RMSE, R²)
# 7.GPU vs CPU performance analysis
# 8.Results and insights

## PROGRAM:
```
# ===== Taxi Fare Prediction: GPU-accelerated regression ANN (PyTorch) =====
import time, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
import torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

torch.manual_seed(42); np.random.seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch:", torch.__version__, "| Device:", DEVICE,
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")

# ---------- 1. Load data ----------
df = sns.load_dataset("taxis")
print("Raw shape:", df.shape)

# ---------- 2. Feature engineering (tip, tolls, total dropped to avoid leakage) ----------
data = df.dropna(subset=["distance", "fare", "pickup", "dropoff", "passengers"]).copy()
data["pickup"], data["dropoff"] = pd.to_datetime(data["pickup"]), pd.to_datetime(data["dropoff"])
data["duration_min"] = (data["dropoff"] - data["pickup"]).dt.total_seconds() / 60
data["hour"], data["dow"] = data["pickup"].dt.hour, data["pickup"].dt.dayofweek
data = data[(data.fare > 0) & (data.distance > 0) & (data.duration_min > 0) & (data.duration_min < 180)]

num_cols = ["distance", "passengers", "duration_min", "hour", "dow"]
cat_cols = ["color", "payment", "pickup_borough", "dropoff_borough"]
X = pd.get_dummies(data[num_cols + cat_cols], columns=cat_cols).astype(np.float32)
y = data["fare"].values.astype(np.float32).reshape(-1, 1)

X_tr, X_tmp, y_tr, y_tmp = train_test_split(X.values, y, test_size=0.3, random_state=42)
X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=42)
xs, ys = StandardScaler(), StandardScaler()
X_tr = xs.fit_transform(X_tr).astype(np.float32); X_va = xs.transform(X_va).astype(np.float32)
X_te = xs.transform(X_te).astype(np.float32)
y_tr_s = ys.fit_transform(y_tr).astype(np.float32); y_va_s = ys.transform(y_va).astype(np.float32)
print("Features:", X.shape[1], "| Train/Val/Test:", len(X_tr), len(X_va), len(X_te))

# ---------- 3. Model ----------
def build_model(in_dim, hidden=(128, 64, 32), dropout=0.1):
    layers, prev = [], in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)

def sync(dev):
    if dev.type == "cuda": torch.cuda.synchronize()

def train_model(model, Xtr, ytr, Xva, yva, device, epochs=100, batch_size=128, lr=1e-3, verbose=True):
    model = model.to(device)
    Xtr, ytr = torch.tensor(Xtr, device=device), torch.tensor(ytr, device=device)
    Xva, yva = torch.tensor(Xva, device=device), torch.tensor(yva, device=device)
    opt, loss_fn = torch.optim.Adam(model.parameters(), lr=lr), nn.MSELoss()
    hist = {"train": [], "val": [], "epoch_time": []}
    n = Xtr.shape[0]
    for ep in range(epochs):
        sync(device); t0 = time.perf_counter()
        model.train(); perm = torch.randperm(n, device=device); running = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            if len(idx) < 2: continue
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(Xtr[idx]), ytr[idx]); loss.backward(); opt.step()
            running += loss.item() * len(idx)
        sync(device); hist["epoch_time"].append(time.perf_counter() - t0)
        model.eval()
        with torch.no_grad(): val = loss_fn(model(Xva), yva).item()
        hist["train"].append(running / n); hist["val"].append(val)
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"Epoch {ep+1:3d}/{epochs} | train {hist['train'][-1]:.4f} | val {val:.4f} | {hist['epoch_time'][-1]*1000:.0f} ms/epoch")
    return model, hist

# ---------- 4. Train on GPU ----------
model = build_model(X_tr.shape[1])
sync(DEVICE); t = time.perf_counter()
model, hist = train_model(model, X_tr, y_tr_s, X_va, y_va_s, DEVICE, epochs=100, batch_size=128)
sync(DEVICE); print(f"\nTotal training time on {DEVICE}: {time.perf_counter() - t:.2f} s")

# ---------- 5. Evaluate ----------
model.eval()
with torch.no_grad():
    pred = ys.inverse_transform(model(torch.tensor(X_te, device=DEVICE)).cpu().numpy())
print(f"Test MAE: ${mean_absolute_error(y_te, pred):.2f} | "
      f"RMSE: ${np.sqrt(mean_squared_error(y_te, pred)):.2f} | R2: {r2_score(y_te, pred):.4f}")

fig, ax = plt.subplots(1, 3, figsize=(17, 4))
ax[0].plot(hist["train"], label="Train"); ax[0].plot(hist["val"], label="Validation")
ax[0].set_yscale("log"); ax[0].set_title("Learning curves"); ax[0].set_xlabel("Epoch"); ax[0].legend()
ax[1].scatter(y_te, pred, alpha=.3); lim = [0, max(y_te.max(), pred.max())]
ax[1].plot(lim, lim, "r--"); ax[1].set_title("Predicted vs Actual fare")
sns.histplot((pred - y_te).ravel(), bins=50, ax=ax[2]); ax[2].set_title("Residuals")
plt.tight_layout(); plt.show()

# ---------- 6. GPU vs CPU benchmark (data bootstrapped to 500k rows, timing only) ----------
N = 500_000
rng = np.random.default_rng(0)
ix = rng.integers(0, len(X_tr), N)
Xb = (X_tr[ix] + rng.normal(0, 0.01, (N, X_tr.shape[1]))).astype(np.float32); yb = y_tr_s[ix]

sizes = {"small": (64, 32), "medium": (256, 128, 64), "large": (1024, 512, 256)}
batches = [256, 4096]
devs = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
if torch.cuda.is_available():   # warm-up
    train_model(build_model(Xb.shape[1]), Xb[:20000], yb[:20000], X_va, y_va_s,
                torch.device("cuda"), epochs=1, batch_size=1024, verbose=False)

rows = []
for name, hid in sizes.items():
    for bs in batches:
        for d in devs:
            _, h = train_model(build_model(Xb.shape[1], hid), Xb, yb, X_va, y_va_s, d,
                               epochs=3, batch_size=bs, verbose=False)
            rows.append({"model": name, "batch_size": bs, "device": d.type,
                         "sec_per_epoch": float(np.mean(h["epoch_time"]))})
            print(f"{name:7s} bs={bs:5d} {d.type:4s} -> {rows[-1]['sec_per_epoch']:.2f} s/epoch")

bench = pd.DataFrame(rows).pivot_table(index=["model", "batch_size"], columns="device",
                                       values="sec_per_epoch").reset_index()
if "cuda" in bench.columns:
    bench["speedup"] = bench["cpu"] / bench["cuda"]
    print("\n", bench.round(3).to_string(index=False))
    lab = [f"{r.model}\nbs={r.batch_size}" for r in bench.itertuples()]; x = np.arange(len(bench))
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    ax[0].bar(x - .19, bench["cpu"], .38, label="CPU"); ax[0].bar(x + .19, bench["cuda"], .38, label="GPU")
    ax[0].set_xticks(x); ax[0].set_xticklabels(lab); ax[0].set_ylabel("Sec / epoch"); ax[0].legend()
    ax[0].set_title("Training time per epoch (500k rows)")
    ax[1].bar(x, bench["speedup"], color="green"); ax[1].axhline(1, color="k", ls="--")
    ax[1].set_xticks(x); ax[1].set_xticklabels(lab); ax[1].set_title("GPU speed-up over CPU (x)")
    plt.tight_layout(); plt.show()

# ---------- 7. Original small dataset: GPU vs CPU ----------
for d in devs:
    _, h = train_model(build_model(X_tr.shape[1]), X_tr, y_tr_s, X_va, y_va_s, d,
                       epochs=10, batch_size=128, verbose=False)
    print(f"Original {len(X_tr)} rows on {d.type}: {np.mean(h['epoch_time']):.4f} s/epoch")
```


