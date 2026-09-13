www.sciencedirect.com/science/article/pii/S0257897226003300

paper_reproduction/
├── data/
│   └── bonding_stats_2.csv
│
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── data.py
│   ├── train.py
│   ├── evaluate.py
│   ├── critical_velocity.py
│   └── shap_analysis.py
│
├── configs/
│   └── paper.yaml
│
├── checkpoints/
├── results/
│   ├── figures/
│   ├── metrics/
│   └── predictions/
│
├── reproduce.py
├── requirements.txt
└── README.md

pip install -r requirements.txt

python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"

python reproduce.py

results/
├── train_indices.npy
├── validation_indices.npy
├── test_indices.npy
├── x_scaler.pkl
├── y_scaler.pkl
│
├── metrics/
│   ├── all_metrics.csv
│   ├── training_history.csv
│   ├── velocity_sweep.csv
│   └── shap_importance.csv
│
├── predictions/
│   ├── train_predictions.csv
│   ├── validation_predictions.csv
│   └── test_predictions.csv
│
└── figures/
    ├── training_curve.png
    ├── train_parity.png
    ├── validation_parity.png
    ├── test_parity.png
    ├── train_residuals.png
    ├── validation_residuals.png
    ├── test_residuals.png
    ├── critical_velocity.png
    └── shap/
        ├── shap_0.png
        ├── shap_1.png
        └── shap_2.png

The next useful step is to make reproduce.py run the entire hyperparameter grid as an L40S batch experiment, with each trial independently seeded and its validation MAE/R² recorded. Then we can identify which configuration reproduces the paper's reported approximately 11.7 / 7.1 / 20.6 μm² test MAEs and 0.99 / 0.97 / 0.99 R² values. That would turn the current implementation into a much stronger reproduction rather than relying on the reconstruction defaults.
