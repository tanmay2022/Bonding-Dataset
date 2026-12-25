
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pysr import PySRRegressor

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score


# =====================================================
# 1. Set random seeds
# =====================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)


# =====================================================
# 2. Load dataset
# =====================================================

data = pd.read_csv('bonding_stats_2.csv')

print("Dataset preview:")
print(data.head())

print("\nDataset statistics:")
print(data.describe())

print("\nMissing values:")
print(data.isnull().sum())

data = data.dropna()


# =====================================================
# 3. Define input and output variables
# =====================================================

X = data[
    [
        'Velocity',
        'Particle Temperature',
        'Substrate Temperature'
    ]
]

y = data[
    [
        'Bonded Area (mm^2)',
        'De-bonded Area (mm^2)',
        'Never Bonded Area (mm^2)'
    ]
]


feature_names = [
    'Velocity',
    'Particle_Temperature',
    'Substrate_Temperature'
]

target_names = [
    'Bonded_Area',
    'Debonded_Area',
    'Never_Bonded_Area'
]


# =====================================================
# 4. Split dataset
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    random_state=SEED
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.18,
    random_state=SEED
)


# Convert to NumPy arrays

X_train = X_train.to_numpy()
X_val = X_val.to_numpy()
X_test = X_test.to_numpy()

y_train = y_train.to_numpy()
y_val = y_val.to_numpy()
y_test = y_test.to_numpy()


print("\nDataset split:")

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# =====================================================
# 5. Initialize PySR models
# =====================================================

pysr_models = {}

y_pred_test = np.zeros_like(y_test, dtype=float)

y_pred_val = np.zeros_like(y_val, dtype=float)


# =====================================================
# 6. Train three independent PySR models
# =====================================================

for i, target_name in enumerate(target_names):

    print("\n==========================================")
    print(f"TRAINING PySR MODEL: {target_name}")
    print("==========================================")

    model = PySRRegressor(

        niterations=1000,

        populations=20,

        population_size=50,

        maxsize=30,

        maxdepth=10,

        binary_operators=[
            "+",
            "-",
            "*",
            "/"
        ],

        unary_operators=[
            "square",
            "sqrt"
        ],

        model_selection="best",

        loss="L2DistLoss()",

        precision=64,

        deterministic=True,

        parallelism="serial",

        random_state=SEED,

        verbosity=1,

        progress=True,

        output_directory=f"PySR_{target_name}",

        warm_start=False

    )

    # Train using training data only

    model.fit(

        X_train,

        y_train[:, i],

        variable_names=feature_names

    )

    # Store trained model

    pysr_models[target_name] = model


    # -------------------------------------------------
    # Display discovered equations
    # -------------------------------------------------

    print(f"\nDiscovered equations: {target_name}")

    print(model.equations_)


    # -------------------------------------------------
    # Display best mathematical equation
    # -------------------------------------------------

    print("\nBest symbolic equation:")

    print(model.sympy())


    # Save equations

    model.equations_.to_csv(

        f"{target_name}_symbolic_equations.csv",

        index=False

    )


    # -------------------------------------------------
    # Validation predictions
    # -------------------------------------------------

    y_pred_val[:, i] = model.predict(X_val)


    # -------------------------------------------------
    # Test predictions
    # -------------------------------------------------

    y_pred_test[:, i] = model.predict(X_test)


    # -------------------------------------------------
    # Validation performance
    # -------------------------------------------------

    val_mae = mean_absolute_error(
        y_val[:, i],
        y_pred_val[:, i]
    )

    val_r2 = r2_score(
        y_val[:, i],
        y_pred_val[:, i]
    )

    print("\nValidation performance:")

    print(f"MAE: {val_mae:.4f} mm^2")

    print(f"R2: {val_r2:.4f}")


# =====================================================
# 7. Evaluate PySR model on test dataset
# =====================================================

print("\n========== TEST RESULTS ==========")

for i, name in enumerate(target_names):

    mae = mean_absolute_error(
        y_test[:, i],
        y_pred_test[:, i]
    )

    r2 = r2_score(
        y_test[:, i],
        y_pred_test[:, i]
    )

    print(f"\n{name}:")

    print(f"MAE: {mae:.4f} mm^2")

    print(f"R2: {r2:.4f}")


# =====================================================
# 8. Validation results
# =====================================================

print("\n========== VALIDATION RESULTS ==========")

for i, name in enumerate(target_names):

    mae = mean_absolute_error(
        y_val[:, i],
        y_pred_val[:, i]
    )

    r2 = r2_score(
        y_val[:, i],
        y_pred_val[:, i]
    )

    print(f"\n{name}:")

    print(f"MAE: {mae:.4f} mm^2")

    print(f"R2: {r2:.4f}")


# =====================================================
# 9. Overall test performance
# =====================================================

overall_mae = mean_absolute_error(
    y_test,
    y_pred_test
)

overall_r2 = r2_score(
    y_test,
    y_pred_test,
    multioutput='uniform_average'
)

print("\n========== OVERALL TEST PERFORMANCE ==========")

print(f"Overall MAE: {overall_mae:.4f} mm^2")

print(f"Overall R2: {overall_r2:.4f}")


# =====================================================
# 10. Save actual vs predicted results
# =====================================================

results = pd.DataFrame({

    'Actual Bonded Area': y_test[:, 0],

    'Predicted Bonded Area': y_pred_test[:, 0],

    'Actual De-bonded Area': y_test[:, 1],

    'Predicted De-bonded Area': y_pred_test[:, 1],

    'Actual Never Bonded Area': y_test[:, 2],

    'Predicted Never Bonded Area': y_pred_test[:, 2]

})

print("\nActual vs Predicted:")

print(results.head(10))

results.to_csv(

    'bonding_prediction_results.csv',

    index=False

)

print("\nPrediction results saved successfully.")


# =====================================================
# 11. Plot actual vs predicted values
# =====================================================

for i, name in enumerate(target_names):

    plt.figure(figsize=(7, 6))

    plt.scatter(

        y_test[:, i],

        y_pred_test[:, i],

        alpha=0.7

    )

    min_val = min(
        y_test[:, i].min(),
        y_pred_test[:, i].min()
    )

    max_val = max(
        y_test[:, i].max(),
        y_pred_test[:, i].max()
    )

    plt.plot(

        [min_val, max_val],

        [min_val, max_val],

        'r--',

        linewidth=2

    )

    plt.xlabel(f'Actual {name} (mm²)')

    plt.ylabel(f'Predicted {name} (mm²)')

    plt.title(f'PySR: Actual vs Predicted {name}')

    plt.grid(
        True,
        linestyle='--',
        alpha=0.5
    )

    plt.tight_layout()

    plt.savefig(

        f'{name}_Actual_vs_Predicted.png',

        dpi=300

    )

    plt.show()


# =====================================================
# 12. Combined Area vs Velocity at Different
#     Particle and Substrate Temperatures
# =====================================================


# Velocity range

velocity_range = np.linspace(

    data['Velocity'].min(),

    data['Velocity'].max(),

    200

)


# Representative particle temperature levels

particle_temp_levels = np.linspace(

    data['Particle Temperature'].min(),

    data['Particle Temperature'].max(),

    4

)


# Representative substrate temperature levels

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
# Prediction function using PySR
# -----------------------------------------------------

def predict_area(

    velocity,

    particle_temp,

    substrate_temp

):

    input_data = np.column_stack((

        velocity,

        np.full(len(velocity), particle_temp),

        np.full(len(velocity), substrate_temp)

    ))

    predictions = np.zeros((len(velocity), 3))


    for i, target_name in enumerate(target_names):

        predictions[:, i] = pysr_models[
            target_name
        ].predict(input_data)


    return predictions


# -----------------------------------------------------
# Combined plot
# -----------------------------------------------------

fig, axes = plt.subplots(

    3,

    3,

    figsize=(18, 15),

    sharex=True

)


for row, substrate_temp in enumerate(
    substrate_temp_levels
):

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
            f'Substrate Temperature = '
            f'{substrate_temp:.1f} °C',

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

    'PySR Symbolic Regression: Combined Effect of '
    'Particle and Substrate Temperatures\n'
    'on Area vs Velocity',

    fontsize=17,

    fontweight='bold',

    y=1.02

)


plt.tight_layout()


# Save high-resolution figure

plt.savefig(

    'PySR_Combined_Area_vs_Velocity.png',

    dpi=300,

    bbox_inches='tight'

)

plt.show()


print(
    "\nPySR Combined Area vs Velocity plot saved successfully."
)


# =====================================================
# 13. Save all final symbolic equations
# =====================================================

with open(

    'PySR_Final_Equations.txt',

    'w'

) as file:

    for target_name, model in pysr_models.items():

        file.write("\n====================================\n")

        file.write(f"{target_name}\n")

        file.write("====================================\n")

        file.write(str(model.sympy()))

        file.write("\n\n")


print("\nAll symbolic equations saved successfully.")

print("\nPySR modeling completed successfully.")

