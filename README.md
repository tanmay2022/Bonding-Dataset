Bonding due to single particle-substrate impact

Number of data points > 1000, hence DNN

Features: velocity, particle temp, substrate temp

Targets: bonding area, debonding area, never bonding area

Hidden layer node numbers: 256, 128, 64, 32

Hyperparameters: Lr, number of epochs etc

Activation: ReLU

Loss function: MSE

Optimizer: Adam

Optimal stopping based on validation metrics

MAE & R2 estimation

Exported to ONNX

