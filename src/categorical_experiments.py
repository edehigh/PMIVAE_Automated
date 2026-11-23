# Extend experimental PMIVAE to retain continuous categorical prediction scores
import numpy as np
import pandas as pd

from src.numerical_experiments import ExperimentalPMIVAE


class CategoricalPMIVAE(ExperimentalPMIVAE):
    def transform(self, X, y=None):
        if not self._fitted:
            raise RuntimeError("The fit method must be called before transform.")

        if not isinstance(X, np.ndarray):
            raise TypeError("'X' must be a NumPy array.")

        X_pre = X.copy()

        if len(self._cont_features) > 0:
            continuous = X_pre[:, self._cont_features]

            if np.isnan(continuous).any():
                X_pre[:, self._cont_features] = (
                    self._imp_mean.fit_transform(continuous)
                )

        if len(self._binary_features) > 0:
            binary = X_pre[:, self._binary_features]

            if np.isnan(binary).any():
                X_pre[:, self._binary_features] = (
                    self._imp_mode.fit_transform(binary)
                )

        # Preserve continuous VAE outputs instead of rounding binary features
        return self._apply_mi(self._vae_model, X_pre)


   # Calculate AE for categorical imputation at originally missing positions
def calculate_categorical_ae(
    original_data,
    imputed_data,
    missing_mask
):
    original_values = original_data.to_numpy()
    imputed_values = imputed_data.to_numpy()

    if original_values.shape != imputed_values.shape:
        raise ValueError("Original and imputed dataset shapes do not match.")

    if missing_mask.shape != original_values.shape:
        raise ValueError("Missing-value mask shape does not match.")

    total_missing = int(missing_mask.sum())

    if total_missing == 0:
        raise ValueError("No missing values available for evaluation.")

    actual = original_values[missing_mask]
    predicted = imputed_values[missing_mask]

    correct = int(np.sum(actual == predicted))
    incorrect = total_missing - correct

    ae = correct / total_missing

    return {
        "Missing Cells": total_missing,
        "Correct Imputations": correct,
        "Incorrect Imputations": incorrect,
        "AE": ae,
        "Remaining Missing": int(imputed_data.isna().sum().sum())
    }


# Train categorical PMIVAE and evaluate imputation using AE
import time
import tensorflow as tf

from src import vae_experimental
from src.categorical_preprocessing import (
    normalize_categories,
    encode_categorical_data,
    decode_categorical_data
)


def evaluate_categorical_pmivae(
    incomplete_data,
    original_data,
    beta=0.01,
    num_samples=200
):
    encoded, encoder, missing_mask, clean_data = (
        encode_categorical_data(incomplete_data)
    )

    original_clean = normalize_categories(original_data)

    if original_clean.shape != clean_data.shape:
        raise ValueError(
            "Original and incomplete dataset shapes do not match."
        )

    tf.keras.backend.clear_session()

    config = vae_experimental.ConfigVAE(
        input_shape=(encoded.shape[1],),
        epochs=200,
        batch_size=32,
        neurons=[10],
        latent_dimension=2,
        optimizer="adam",
        loss="mean_squared_error",
        activation="relu",
        output_activation="sigmoid",
        verbose=0,
        beta=beta
    )

    model = CategoricalPMIVAE(
        config_vae=config,
        num_samples=num_samples
    )

    start_time = time.perf_counter()

    model.fit(encoded)
    predictions = model.transform(encoded)

    imputed_data = decode_categorical_data(
        predictions,
        encoder,
        missing_mask,
        clean_data
    )

    runtime = time.perf_counter() - start_time

    metrics = calculate_categorical_ae(
        original_clean,
        imputed_data,
        missing_mask
    )

    metrics.update({
        "Beta": beta,
        "Latent Samples": num_samples,
        "Runtime (seconds)": runtime,
        "Observed Preserved": bool(
            np.array_equal(
                imputed_data.to_numpy()[~missing_mask],
                clean_data.to_numpy()[~missing_mask]
            )
        )
    })

    return metrics, imputed_data



# Save an imputed categorical dataset without adding headers or row indices
from pathlib import Path


def save_categorical_imputation(
    incomplete_path,
    original_path,
    output_path,
    beta=0.01,
    num_samples=200
):
    incomplete_data = pd.read_excel(incomplete_path, header=None)
    original_data = pd.read_excel(original_path, header=None)

    metrics, imputed_data = evaluate_categorical_pmivae(
        incomplete_data=incomplete_data,
        original_data=original_data,
        beta=beta,
        num_samples=num_samples
    )

    if metrics["Remaining Missing"] != 0:
        raise ValueError("The imputed dataset still contains missing values.")

    if not metrics["Observed Preserved"]:
        raise ValueError("Originally observed values were modified.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    imputed_data.to_excel(
        output_path,
        index=False,
        header=False
    )

    metrics["Dataset"] = Path(incomplete_path).name
    metrics["Output File"] = str(output_path)

    return metrics


# Process categorical datasets with checkpointing and resume support
def run_categorical_batch(
    data_root,
    original_root,
    output_root,
    checkpoint_path,
    folders=("C4", "HOV", "MUSH", "Splice", "TTTTEG"),
    beta=0.01,
    num_samples=200
):
    data_root = Path(data_root)
    original_root = Path(original_root)
    output_root = Path(output_root)
    checkpoint_path = Path(checkpoint_path)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    if checkpoint_path.exists():
        results = pd.read_csv(checkpoint_path)
    else:
        results = pd.DataFrame()

    completed = (
        set(results["Dataset Key"])
        if "Dataset Key" in results.columns
        else set()
    )

    for folder in folders:
        original_path = original_root / f"{folder}.xlsx"

        for incomplete_path in sorted((data_root / folder).glob("*.xlsx")):
            dataset_key = f"{folder}/{incomplete_path.name}"
            output_path = output_root / folder / incomplete_path.name

            if dataset_key in completed and output_path.exists():
                print(f"Skipping completed: {dataset_key}")
                continue

            print(f"Processing: {dataset_key}")

            try:
                metrics = save_categorical_imputation(
                    incomplete_path=incomplete_path,
                    original_path=original_path,
                    output_path=output_path,
                    beta=beta,
                    num_samples=num_samples
                )

                metrics["Dataset Key"] = dataset_key
                metrics["Folder"] = folder
                metrics["Status"] = "Completed"

                results = results[
                    results.get(
                        "Dataset Key",
                        pd.Series(dtype=str)
                    ) != dataset_key
                ] if not results.empty else results

                results = pd.concat(
                    [results, pd.DataFrame([metrics])],
                    ignore_index=True
                )

                results.to_csv(checkpoint_path, index=False)
                completed.add(dataset_key)

                print(f"Completed: {dataset_key} | AE={metrics['AE']:.4f}")

            except Exception as error:
                print(f"Failed: {dataset_key} | {error}")

    return results