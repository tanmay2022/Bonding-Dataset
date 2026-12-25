
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import onnxruntime as ort


# =====================================================
# 1. Load dataset
# =====================================================

data = pd.read_csv('bonding_stats_2.csv')

data = data.dropna()


# =====================================================
# 2. Load ONNX model
# =====================================================

session = ort.InferenceSession(
    'bonding_neural_network.onnx',
    providers=['CPUExecutionProvider']
)

input_name = session.get_inputs()[0].name

output_name = session.get_outputs()[0].name


# =====================================================
# 3. Prediction function
# =====================================================

def predict_area(velocity, particle_temp, substrate_temp):

    input_data = np.column_stack((

        velocity,

        particle_temp,

        substrate_temp

    )).astype(np.float32)

    prediction = session.run(

        [output_name],

        {input_name: input_data}

    )[0]

    return prediction


# =====================================================
# 4. Velocity range
# =====================================================

velocity_range = np.linspace(

    data['Velocity'].min(),

    data['Velocity'].max(),

    200

)


# =====================================================
# 5. Temperature levels
# =====================================================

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


# =====================================================
# 6. Area names
# =====================================================

area_names = [

    'Bonded Area',

    'De-bonded Area',

    'Never Bonded Area'

]


# =====================================================
# 7. Combined plot
# =====================================================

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

                np.full_like(
                    velocity_range,
                    particle_temp
                ),

                np.full_like(
                    velocity_range,
                    substrate_temp
                )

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
            'Velocity',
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


# =====================================================
# 8. Figure title
# =====================================================

plt.suptitle(

    'Combined Effect of Particle and Substrate Temperatures\n'
    'on Area vs Velocity',

    fontsize=17,

    fontweight='bold',

    y=1.02

)

plt.tight_layout()


# =====================================================
# 9. Save figure
# =====================================================

plt.savefig(

    'Combined_Area_vs_Velocity.png',

    dpi=300,

    bbox_inches='tight'

)

plt.show()

print("Combined plot saved successfully!")

