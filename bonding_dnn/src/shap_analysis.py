from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch

import shap


FEATURE_NAMES = [
    "Velocity",
    "Particle Temperature",
    "Substrate Temperature",
]

TARGET_NAMES = [
    "Bonded Area",
    "De-bonded Area",
    "Never-Bonded Area",
]


class SingleOutputModel(
    torch.nn.Module
):

    def __init__(
        self,
        model,
        output_index,
    ):

        super().__init__()

        self.model = model

        self.output_index = (
            output_index
        )

    def forward(self, x):

        return self.model(x)[
            :, self.output_index
        ].unsqueeze(1)


def compute_shap(
    model,
    X_background,
    X_explain,
    device,
):

    model.eval()

    background = torch.tensor(
        X_background,
        dtype=torch.float32,
        device=device,
    )

    explain = torch.tensor(
        X_explain,
        dtype=torch.float32,
        device=device,
    )

    shap_values_all = []

    for output_index in range(3):

        output_model = (
            SingleOutputModel(
                model,
                output_index,
            )
            .to(device)
        )

        explainer = shap.DeepExplainer(
            output_model,
            background,
        )

        values = explainer.shap_values(
            explain
        )

        # SHAP versions differ:
        # some return a list for multi-output
        # wrappers; this wrapper is scalar output.

        if isinstance(values, list):
            values = values[0]

        values = np.asarray(
            values
        )

        if values.ndim == 3:
            values = values[:, :, 0]

        shap_values_all.append(
            values
        )

    return shap_values_all


def mean_absolute_shap(
    shap_values,
):

    rows = []

    for target, values in zip(
        TARGET_NAMES,
        shap_values,
    ):

        importance = np.mean(
            np.abs(values),
            axis=0,
        )

        for feature, value in zip(
            FEATURE_NAMES,
            importance,
        ):

            rows.append({
                "Output": target,
                "Feature": feature,
                "MeanAbsSHAP": value,
            })

    return pd.DataFrame(rows)


def plot_shap_importance(
    shap_values,
    output_dir,
):

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for target_index, (
        target,
        values,
    ) in enumerate(
        zip(
            TARGET_NAMES,
            shap_values,
        )
    ):

        importance = np.mean(
            np.abs(values),
            axis=0,
        )

        order = np.argsort(
            importance
        )

        plt.figure(
            figsize=(7, 4.5)
        )

        plt.barh(
            np.array(
                FEATURE_NAMES
            )[order],
            importance[order],
        )

        plt.xlabel(
            "Mean |SHAP value|"
        )

        plt.title(
            f"SHAP feature importance: {target}"
        )

        plt.grid(
            axis="x",
            alpha=0.25,
        )

        plt.tight_layout()

        plt.savefig(
            output_dir
            / f"shap_{target_index}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()


def save_shap_results(
    shap_values,
    output_csv,
):

    output_csv = Path(
        output_csv
    )

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    table = mean_absolute_shap(
        shap_values
    )

    table.to_csv(
        output_csv,
        index=False,
    )

    return table
