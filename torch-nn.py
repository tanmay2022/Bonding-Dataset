
import copy
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score


# =====================================================
# 1. Set random seeds for reproducibility
# =====================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# =====================================================
# 2. Load dataset
# =====================================================

data = pd.read_csv('bonding_stats_2.csv')

print("Dataset preview:")
print(data.head())

print("\nDataset statistics:")
print(data.describe())

# Check missing values
print("\nMissing values:")
print(data.isnull().sum())

# Remove rows containing missing values
data = data.dropna()

# =====================================================
# 3. Define input and output variables
# =====================================================

X = data[
    ['Velocity',
     'Particle Temperature',
     'Substrate Temperature']
]

y = data[
    ['Bonded Area (mm^2)',
     'De-bonded Area (mm^2)',
     'Never Bonded Area (mm^2)']
]

# =====================================================
# 4. Split dataset
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.15,
    random_state=SEED
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=0.18,
    random_state=SEED
)

# =====================================================
# 5. Standardize input and output variables
# =====================================================

X_scaler = StandardScaler()
y_scaler = StandardScaler()

# Fit scalers ONLY on training data
X_train_scaled = X_scaler.fit_transform(X_train)
X_val_scaled = X_scaler.transform(X_val)
X_test_scaled = X_scaler.transform(X_test)

y_train_scaled = y_scaler.fit_transform(y_train)
y_val_scaled = y_scaler.transform(y_val)
y_test_scaled = y_scaler.transform(y_test)

# =====================================================
# 6. Convert data into PyTorch tensors
# =====================================================

X_train_tensor = torch.tensor(
    X_train_scaled, dtype=torch.float32
)

X_val_tensor = torch.tensor(
    X_val_scaled, dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test_scaled, dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train_scaled, dtype=torch.float32
)

y_val_tensor = torch.tensor(
    y_val_scaled, dtype=torch.float32
)

y_test_tensor = torch.tensor(
    y_test_scaled, dtype=torch.float32
)

# =====================================================
# 7. Create mini-batch training DataLoader
# =====================================================

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

# =====================================================
# 8. Define neural network
# =====================================================

class NeuralNetwork(nn.Module):

    def __init__(self):

        super(NeuralNetwork, self).__init__()

        self.network = nn.Sequential(

            nn.Linear(3, 256),
            nn.ReLU(),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 3),

            # Enforce non-negative predictions
            nn.Softplus()

        )

    def forward(self, x):

        return self.network(x)


# =====================================================
# 9. Initialize model, loss, and optimizer
# =====================================================

model = NeuralNetwork()

criterion = nn.MSELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.0001,
    weight_decay=0.00001
)

# =====================================================
# 10. Training configuration
# =====================================================

num_epochs = 300

patience = 20

best_loss = float('inf')

no_improvement_counter = 0

best_model_weights = copy.deepcopy(
    model.state_dict()
)

# =====================================================
# 11. Training loop with early stopping
# =====================================================

for epoch in range(num_epochs):

    model.train()

    train_loss = 0.0

    for X_batch, y_batch in train_loader:

        optimizer.zero_grad()

        y_pred = model(X_batch)

        loss = criterion(y_pred, y_batch)

        loss.backward()

        optimizer.step()

        train_loss += loss.item() * X_batch.size(0)

    train_loss /= len(train_loader.dataset)

    # -------------------------------
    # Validation
    # -------------------------------

    model.eval()

    with torch.no_grad():

        y_pred_val = model(X_val_tensor)

        val_loss = criterion(
            y_pred_val,
            y_val_tensor
        ).item()

    # -------------------------------
    # Early stopping
    # -------------------------------

    if val_loss < best_loss:

        best_loss = val_loss

        best_model_weights = copy.deepcopy(
            model.state_dict()
        )

        no_improvement_counter = 0

    else:

        no_improvement_counter += 1

    # -------------------------------
    # Print training progress
    # -------------------------------

    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch [{epoch+1}/{num_epochs}], "
            f"Train Loss: {train_loss:.6f}, "
            f"Validation Loss: {val_loss:.6f}"
        )

    # -------------------------------
    # Stop if no improvement
    # -------------------------------

    if no_improvement_counter >= patience:

        print(
            f"\nEarly stopping at epoch {epoch+1}"
        )

        break


# =====================================================
# 12. Restore best model weights
# =====================================================

model.load_state_dict(best_model_weights)

print("\nBest validation loss:", best_loss)

# =====================================================
# 13. Evaluate model
# =====================================================

model.eval()

with torch.no_grad():

    y_pred_test_scaled = model(X_test_tensor).numpy()

    y_pred_val_scaled = model(X_val_tensor).numpy()


# Convert predictions back to original units
y_pred_test = y_scaler.inverse_transform(
    y_pred_test_scaled
)

y_pred_val = y_scaler.inverse_transform(
    y_pred_val_scaled
)

# Actual values in original units
y_test_actual = y_test.values

y_val_actual = y_val.values

# =====================================================
# 14. Calculate performance metrics
# =====================================================

target_names = [
    'Bonded Area',
    'De-bonded Area',
    'Never Bonded Area'
]

print("\n========== TEST RESULTS ==========")

for i, name in enumerate(target_names):

    mae = mean_absolute_error(
        y_test_actual[:, i],
        y_pred_test[:, i]
    )

    r2 = r2_score(
        y_test_actual[:, i],
        y_pred_test[:, i]
    )

    print(f"\n{name}:")
    print(f"MAE: {mae:.4f} mm^2")
    print(f"R2: {r2:.4f}")


print("\n========== VALIDATION RESULTS ==========")

for i, name in enumerate(target_names):

    mae = mean_absolute_error(
        y_val_actual[:, i],
        y_pred_val[:, i]
    )

    r2 = r2_score(
        y_val_actual[:, i],
        y_pred_val[:, i]
    )

    print(f"\n{name}:")
    print(f"MAE: {mae:.4f} mm^2")
    print(f"R2: {r2:.4f}")


# =====================================================
# 15. Overall performance
# =====================================================

overall_mae = mean_absolute_error(
    y_test_actual,
    y_pred_test
)

overall_r2 = r2_score(
    y_test_actual,
    y_pred_test,
    multioutput='uniform_average'
)

print("\n========== OVERALL TEST PERFORMANCE ==========")

print(f"Overall MAE: {overall_mae:.4f} mm^2")

print(f"Overall R2: {overall_r2:.4f}")


# =====================================================
# 16. Compare actual and predicted values
# =====================================================

results = pd.DataFrame({

    'Actual Bonded Area': y_test_actual[:, 0],
    'Predicted Bonded Area': y_pred_test[:, 0],

    'Actual De-bonded Area': y_test_actual[:, 1],
    'Predicted De-bonded Area': y_pred_test[:, 1],

    'Actual Never Bonded Area': y_test_actual[:, 2],
    'Predicted Never Bonded Area': y_pred_test[:, 2]

})

print("\nActual vs Predicted:")
print(results.head(10))

results.to_csv(
    'bonding_prediction_results.csv',
    index=False
)

print("\nPrediction results saved successfully.")

# Plot actual vs predicted values
plt.scatter(y_test_actual[:, 0], y_pred_test[:, 0])
plt.xlabel('Actual Bonded Area (mm^2)')
plt.ylabel('Predicted Bonded Area (mm^2)')
plt.title('Actual vs Predicted Bonded Area')
plt.show()

plt.scatter(y_test_actual[:, 1], y_pred_test[:, 1])
plt.xlabel('Actual De-bonded Area (mm^2)')
plt.ylabel('Predicted De-bonded Area (mm^2)')
plt.title('Actual vs Predicted De-bonded Area')
plt.show()

plt.scatter(y_test_actual[:, 2], y_pred_test[:, 2])
plt.xlabel('Actual Never Bonded Area (mm^2)')
plt.ylabel('Predicted Never Bonded Area (mm^2)')
plt.title('Actual vs Predicted Never Bonded Area')
plt.show()


# =====================================================
# 17. Combined Area vs Velocity at Different
#     Particle and Substrate Temperatures
# =====================================================

# Velocity range
velocity_range = np.linspace(
    data['Velocity'].min(),
    data['Velocity'].max(),
    200
)

# Select representative temperature levels
particle_temp_levels = np.linspace(
    data['Particle Temperature'].min(),
    data['Particle Temperature'].max(),
    4
)

substrate_temp_levels = np.linspace(
    data['Substrate Temperature'].min(),
    data['Substrate Temperature'].max(),
    3
)

# Area names
area_names = [
    'Bonded Area',
    'De-bonded Area',
    'Never Bonded Area'
]


# -----------------------------------------------------
# Prediction function
# -----------------------------------------------------

def predict_area(velocity, particle_temp, substrate_temp):

    input_data = pd.DataFrame({

        'Velocity': velocity,

        'Particle Temperature': particle_temp,

        'Substrate Temperature': substrate_temp

    })

    input_scaled = X_scaler.transform(input_data)

    input_tensor = torch.tensor(
        input_scaled,
        dtype=torch.float32
    )

    model.eval()

    with torch.no_grad():

        prediction_scaled = model(input_tensor).numpy()

    prediction = y_scaler.inverse_transform(
        prediction_scaled
    )

    return prediction


# -----------------------------------------------------
# Combined plot
# -----------------------------------------------------

fig, axes = plt.subplots(
    3, 3,
    figsize=(18, 15),
    sharex=True
)

for row, substrate_temp in enumerate(substrate_temp_levels):

    for col, area_name in enumerate(area_names):

        ax = axes[row, col]

        for particle_temp in particle_temp_levels:

            predictions = predict_area(

                velocity_range,

                particle_temp,

                substrate_temp

            )

            ax.plot(

                velocity_range,

                predictions[:, col],

                linewidth=2,

                label=f'{particle_temp:.1f} °C'

            )

        ax.set_title(

            f'{area_name}\n'
            f'Substrate Temperature = {substrate_temp:.1f} °C',

            fontsize=12

        )

        ax.set_xlabel(
            'Velocity (m/s)',
            fontsize=11
        )

        ax.set_ylabel(
            f'{area_name} (mm²)',
            fontsize=11
        )

        ax.grid(
            True,
            linestyle='--',
            alpha=0.5
        )

        ax.legend(
            title='Particle Temperature',
            fontsize=9
        )


# Overall figure title
plt.suptitle(

    'Combined Effect of Particle and Substrate Temperatures\n'
    'on Area vs Velocity',

    fontsize=17,
    fontweight='bold',
    y=1.02

)

plt.tight_layout()

# Save high-resolution figure
plt.savefig(

    'Combined_Area_vs_Velocity.png',

    dpi=300,

    bbox_inches='tight'

)

plt.show()

print(
    "Combined Area vs Velocity plot saved successfully."
)

