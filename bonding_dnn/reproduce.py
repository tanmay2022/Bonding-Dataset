import random
from pathlib import Path

import numpy as np
import torch

from src.data import (
    load_dataset,
    prepare_data,
)

from src.model import (
    BondingANN,
)

from src.evaluate import (
    evaluate_all,
    training_curve,
)

from src.critical_velocity import (
    predict_velocity_sweep,
    estimate_transition,
    save_velocity_results,
    plot_velocity_curve,
)

from src.shap_analysis import (
    compute_shap,
    plot_shap_importance,
    save_shap_results,
)


# ============================================================
# Configuration
# ============================================================

SEED = 42

CSV_PATH = (
    Path("data")
    / "bonding_stats_2.csv"
)

RESULTS = Path(
    "results"
)

CHECKPOINTS = Path(
    "checkpoints"
)

MAX_EPOCHS = 5000

BATCH_SIZE = 32

LEARNING_RATE = 1e-3

WEIGHT_DECAY = 1e-5

PATIENCE = 200


# ============================================================
# Reproducibility
# ============================================================

random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(
        SEED
    )

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


# ============================================================
# Device
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "\n========================================"
)

print(
    "PyTorch Bonding ANN reproduction"
)

print(
    "========================================"
)

print(
    "Device:",
    device
)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print(
        "CUDA:",
        torch.version.cuda
    )


# ============================================================
# Directories
# ============================================================

RESULTS.mkdir(
    parents=True,
    exist_ok=True,
)

CHECKPOINTS.mkdir(
    parents=True,
    exist_ok=True,
)

(
    RESULTS / "figures"
).mkdir(
    parents=True,
    exist_ok=True,
)

(
    RESULTS / "metrics"
).mkdir(
    parents=True,
    exist_ok=True,
)

(
    RESULTS / "predictions"
).mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Load data
# ============================================================

df = load_dataset(
    CSV_PATH
)


# ============================================================
# Prepare
# ============================================================

data = prepare_data(
    df,
    output_dir=RESULTS,
    seed=SEED,
)


# ============================================================
# Convert arrays to tensors
# ============================================================

X_train = torch.tensor(
    data["X_train"],
    dtype=torch.float32,
)

y_train = torch.tensor(
    data["y_train"],
    dtype=torch.float32,
)

X_val = torch.tensor(
    data["X_val"],
    dtype=torch.float32,
)

y_val = torch.tensor(
    data["y_val"],
    dtype=torch.float32,
)


# ============================================================
# DataLoader
# ============================================================

from torch.utils.data import (
    TensorDataset,
    DataLoader,
)


train_loader = DataLoader(
    TensorDataset(
        X_train,
        y_train,
    ),
    batch_size=BATCH_SIZE,
    shuffle=True,
)


val_loader = DataLoader(
    TensorDataset(
        X_val,
        y_val,
    ),
    batch_size=BATCH_SIZE,
    shuffle=False,
)


# ============================================================
# Model
# ============================================================

model = BondingANN().to(
    device
)


n_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(
    f"\nTrainable parameters: "
    f"{n_parameters:,}"
)

assert (
    n_parameters == 44835
), (
    "Architecture does not have "
    "the expected 44,835 parameters."
)


# ============================================================
# Loss
# ============================================================

criterion = torch.nn.MSELoss()


# ============================================================
# Optimizer
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)


# ============================================================
# Training
# ============================================================

best_val_loss = float(
    "inf"
)

best_state = None

epochs_without_improvement = 0

history = []


for epoch in range(
    1,
    MAX_EPOCHS + 1,
):

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    model.train()

    train_loss_sum = 0.0

    for xb, yb in train_loader:

        xb = xb.to(
            device
        )

        yb = yb.to(
            device
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        prediction = model(
            xb
        )

        loss = criterion(
            prediction,
            yb,
        )

        loss.backward()

        optimizer.step()

        train_loss_sum += (
            loss.item()
            * xb.shape[0]
        )

    train_loss = (
        train_loss_sum
        / len(train_loader.dataset)
    )


    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    model.eval()

    val_loss_sum = 0.0

    with torch.no_grad():

        for xb, yb in val_loader:

            xb = xb.to(
                device
            )

            yb = yb.to(
                device
            )

            prediction = model(
                xb
            )

            loss = criterion(
                prediction,
                yb,
            )

            val_loss_sum += (
                loss.item()
                * xb.shape[0]
            )

    val_loss = (
        val_loss_sum
        / len(val_loader.dataset)
    )


    history.append([
        epoch,
        train_loss,
        val_loss,
    ])


    # --------------------------------------------------------
    # Best model
    # --------------------------------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_state = {
            key: value.detach().cpu().clone()
            for key, value
            in model.state_dict().items()
        }

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1


    # --------------------------------------------------------
    # Logging
    # --------------------------------------------------------

    if (
        epoch == 1
        or epoch % 100 == 0
    ):

        print(
            f"Epoch {epoch:5d} | "
            f"train={train_loss:.8f} | "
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
            f"\nEarly stopping at "
            f"epoch {epoch}"
        )

        break


# ============================================================
# Restore best model
# ============================================================

model.load_state_dict(
    best_state
)

model.eval()


# ============================================================
# Save checkpoint
# ============================================================

torch.save(
    {
        "model_state_dict":
            model.state_dict(),

        "best_validation_loss":
            best_val_loss,

        "epoch":
            epoch,

        "seed":
            SEED,

        "architecture":
            [3, 256, 128, 64, 32, 3],

        "learning_rate":
            LEARNING_RATE,

        "weight_decay":
            WEIGHT_DECAY,

        "batch_size":
            BATCH_SIZE,
    },
    CHECKPOINTS
    / "bonding_ann.pt",
)


# ============================================================
# Save training curve
# ============================================================

history = np.asarray(
    history
)

np.savetxt(
    RESULTS
    / "metrics"
    / "training_history.csv",
    history,
    delimiter=",",
    header="epoch,train_loss,val_loss",
    comments="",
)

training_curve(
    history,
    RESULTS
    / "figures"
    / "training_curve.png",
)


# ============================================================
# Evaluate
# ============================================================

scalers = {
    "x_scaler":
        data["x_scaler"],

    "y_scaler":
        data["y_scaler"],
}

metrics = evaluate_all(
    model=model,
    datasets=data,
    scalers=scalers,
    device=device,
    results_dir=RESULTS,
)


# ============================================================
# Critical velocity
# ============================================================

velocity_result = (
    predict_velocity_sweep(
        model=model,
        x_scaler=data["x_scaler"],
        y_scaler=data["y_scaler"],
        device=device,

        velocity_min=300,
        velocity_max=1000,
        velocity_step=1,

        particle_temperature=300,
        substrate_temperature=300,
    )
)

save_velocity_results(
    velocity_result,
    RESULTS
    / "metrics"
    / "velocity_sweep.csv",
)

transition = estimate_transition(
    velocity_result
)

print(
    "\nCritical-velocity analysis:"
)

print(
    f"Maximum dA/dV transition: "
    f"{transition['velocity_m_s']:.1f} m/s"
)

plot_velocity_curve(
    velocity_result,
    RESULTS
    / "figures"
    / "critical_velocity.png",
    critical_velocity=
        transition["velocity_m_s"],
)


# ============================================================
# SHAP
# ============================================================

print(
    "\nCalculating SHAP values..."
)

# Use training data as background.
#
# For this small dataset, using 100-200 representative
# background points is sufficient.

rng = np.random.default_rng(
    SEED
)

background_size = min(
    100,
    len(data["X_train"]),
)

background_indices = (
    rng.choice(
        len(data["X_train"]),
        size=background_size,
        replace=False,
    )
)

background = (
    data["X_train"]
    [background_indices]
)

# Explain the test set.

explain = data["X_test"]


shap_values = compute_shap(
    model=model,
    X_background=background,
    X_explain=explain,
    device=device,
)


save_shap_results(
    shap_values,
    RESULTS
    / "metrics"
    / "shap_importance.csv",
)

plot_shap_importance(
    shap_values,
    RESULTS
    / "figures"
    / "shap",
)


# ============================================================
# Final report
# ============================================================

print(
    "\n========================================"
)

print(
    "REPRODUCTION COMPLETE"
)

print(
    "========================================"
)

print(
    f"Best validation MSE: "
    f"{best_val_loss:.8f}"
)

print(
    f"Epoch: {epoch}"
)

print(
    f"Parameters: {n_parameters:,}"
)

print(
    "\nResults:"
)

print(
    RESULTS.resolve()
)

print(
    "\nCheckpoint:"
)

print(
    (
        CHECKPOINTS
        / "bonding_ann.pt"
    ).resolve()
)
