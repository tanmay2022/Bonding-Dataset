import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_error, r2_score

from torch.utils.data import TensorDataset, DataLoader


# ============================================================
# Configuration
# ============================================================

SEED = 42

LR = 1e-3
WEIGHT_DECAY = 1e-5

BATCH_SIZE = 32

MAX_EPOCHS = 5000
PATIENCE = 200

CSV = "data/bonding_stats_2.csv"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# Determinism
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.use_deterministic_algorithms(
    True,
    warn_only=True
)


# ============================================================
# Load
# ============================================================

df = pd.read_csv(CSV)

features = [
    "Velocity",
    "Particle Temperature",
    "Substrate Temperature"
]

targets = [
    "Bonded Area (mm^2)",
    "De-bonded Area (mm^2)",
    "Never Bonded Area (mm^2)"
]

X = df[features].to_numpy(
    dtype=np.float32
)

y = df[targets].to_numpy(
    dtype=np.float32
)


# ============================================================
# Convert area:
#
# mm² -> μm²
#
# 1 mm² = 10^6 μm²
# ============================================================

y = y * 1e6


# ============================================================
# 70 / 15 / 15 split
# ============================================================

indices = np.arange(len(df))

train_idx, remaining_idx = train_test_split(
    indices,
    test_size=0.30,
    random_state=SEED
)

val_idx, test_idx = train_test_split(
    remaining_idx,
    test_size=0.50,
    random_state=SEED
)


print(
    len(train_idx),
    len(val_idx),
    len(test_idx)
)


# ============================================================
# Save indices
# ============================================================

np.save(
    "results/train_indices.npy",
    train_idx
)

np.save(
    "results/validation_indices.npy",
    val_idx
)

np.save(
    "results/test_indices.npy",
    test_idx
)


# ============================================================
# Scale inputs
# ============================================================

x_scaler = StandardScaler()

X_train = x_scaler.fit_transform(
    X[train_idx]
)

X_val = x_scaler.transform(
    X[val_idx]
)

X_test = x_scaler.transform(
    X[test_idx]
)


# ============================================================
# Scale outputs
# ============================================================

y_scaler = MinMaxScaler()

y_train = y_scaler.fit_transform(
    y[train_idx]
)

y_val = y_scaler.transform(
    y[val_idx]
)

y_test = y_scaler.transform(
    y[test_idx]
)


# ============================================================
# Tensors
# ============================================================

X_train = torch.tensor(
    X_train,
    dtype=torch.float32
)

y_train = torch.tensor(
    y_train,
    dtype=torch.float32
)

X_val = torch.tensor(
    X_val,
    dtype=torch.float32
)

y_val = torch.tensor(
    y_val,
    dtype=torch.float32
)

X_test = torch.tensor(
    X_test,
    dtype=torch.float32
)

y_test = torch.tensor(
    y_test,
    dtype=torch.float32
)


# ============================================================
# DataLoader
# ============================================================

train_loader = DataLoader(
    TensorDataset(
        X_train,
        y_train
    ),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    TensorDataset(
        X_val,
        y_val
    ),
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# Model
# ============================================================

from model import BondingANN

model = BondingANN().to(
    DEVICE
)

print(model)

print(
    "Parameters:",
    sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
)


# ============================================================
# Loss
# ============================================================

criterion = nn.MSELoss()


# ============================================================
# Adam
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# Training
# ============================================================

best_loss = float("inf")

best_state = None

epochs_without_improvement = 0

history = []


for epoch in range(
    1,
    MAX_EPOCHS + 1
):

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    model.train()

    total_loss = 0.0

    for xb, yb in train_loader:

        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        optimizer.zero_grad()

        pred = model(xb)

        loss = criterion(
            pred,
            yb
        )

        loss.backward()

        optimizer.step()

        total_loss += (
            loss.item()
            * len(xb)
        )

    train_loss = (
        total_loss
        / len(train_loader.dataset)
    )


    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    model.eval()

    total_loss = 0.0

    with torch.no_grad():

        for xb, yb in val_loader:

            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            pred = model(xb)

            loss = criterion(
                pred,
                yb
            )

            total_loss += (
                loss.item()
                * len(xb)
            )

    val_loss = (
        total_loss
        / len(val_loader.dataset)
    )


    history.append(
        [
            epoch,
            train_loss,
            val_loss
        ]
    )


    # --------------------------------------------------------
    # Best checkpoint
    # --------------------------------------------------------

    if val_loss < best_loss:

        best_loss = val_loss

        best_state = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1


    # --------------------------------------------------------
    # Log
    # --------------------------------------------------------

    if (
        epoch == 1
        or epoch % 100 == 0
    ):

        print(
            f"{epoch:5d} "
            f"train={train_loss:.8f} "
            f"val={val_loss:.8f}"
        )


    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print(
            "Early stopping."
        )

        break


# ============================================================
# Restore best model
# ============================================================

model.load_state_dict(
    best_state
)


torch.save(
    {
        "model": model.state_dict(),
        "epoch": epoch,
        "validation_loss": best_loss,
    },
    "checkpoints/bonding_ann.pt"
)
