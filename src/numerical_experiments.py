
# Evaluate a numerical dataset using the original or experimental PMIVAE
import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler

from authors_code.pmivae.pmi import PMIVAE
from authors_code.pmivae.vae import ConfigVAE
from src import vae_experimental
from src.imputation_utils import (
    preserve_observed_values,
    calculate_nrms
)


class ExperimentalPMIVAE(PMIVAE):
    def __init__(self, config_vae, num_samples):
        super().__init__(config_vae, num_samples)
        self._vae_model = vae_experimental.VariationalAutoEncoder(config_vae)



def evaluate_numerical_pmivae(
    incomplete_values,
    original_values,
    beta=1.0,
    seed=None,
    num_samples=200,
    return_imputed=False
):
    missing_mask = np.isnan(incomplete_values)

    scaler = MinMaxScaler()
    scaled_values = scaler.fit_transform(incomplete_values)

    tf.keras.backend.clear_session()
    if seed is not None:
        tf.keras.utils.set_random_seed(seed)

    config_params = {
        "input_shape": (incomplete_values.shape[1],),
        "epochs": 200,
        "batch_size": 32,
        "neurons": [10],
        "latent_dimension": 2,
        "optimizer": "adam",
        "loss": "mean_squared_error",
        "activation": "relu",
        "output_activation": "sigmoid",
        "verbose": 0
    }

    if beta == 1.0:
        config = ConfigVAE(**config_params)
        model = PMIVAE(
            config_vae=config,
            num_samples=num_samples
        )
    else:
        config = vae_experimental.ConfigVAE(
            **config_params,
            beta=beta
        )
        model = ExperimentalPMIVAE(
            config_vae=config,
            num_samples=num_samples
        )

    start_time = time.perf_counter()

    model.fit(scaled_values)
    reconstructed = model.transform(scaled_values)

    imputed_scaled = preserve_observed_values(
        scaled_values,
        reconstructed
    )

    imputed_values = scaler.inverse_transform(imputed_scaled)

    runtime = time.perf_counter() - start_time

    nrms = calculate_nrms(
        original_values,
        imputed_values,
        missing_mask
    )

    # Return evaluation metrics and optionally the completed dataset
    result = {
        "Beta": beta,
        "Seed": seed,
        "NRMS": nrms,
        "Runtime (seconds)": runtime,
        "Remaining Missing": np.isnan(imputed_values).sum(),
        "Observed Preserved": np.allclose(
            imputed_values[~missing_mask],
            incomplete_values[~missing_mask]
        )
    }

    if return_imputed:
        return result, imputed_values

    return result



# Evaluate PMIVAE across random seeds and optionally save imputed datasets
def evaluate_numerical_reproducibility(
    incomplete_values,
    original_values,
    seeds=(1, 21, 42, 100, 123),
    models=("original", "experimental"),
    output_dir=None
):
    model_betas = {
        "original": 1.0,
        "experimental": 0.01
    }

    invalid_models = set(models) - set(model_betas)

    if invalid_models:
        raise ValueError(
            f"Unsupported models: {sorted(invalid_models)}"
        )

    if not models:
        raise ValueError("Select at least one PMIVAE model.")

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for model_name in models:
        beta = model_betas[model_name]

        for seed in seeds:
            if output_dir is not None:
                metrics, imputed_values = evaluate_numerical_pmivae(
                    incomplete_values,
                    original_values,
                    beta=beta,
                    seed=seed,
                    return_imputed=True
                )

                model_output_dir = output_dir / model_name
                model_output_dir.mkdir(
                    parents=True,
                    exist_ok=True
                )

                output_path = (
                    model_output_dir / f"seed_{seed}.xlsx"
                )

                pd.DataFrame(imputed_values).to_excel(
                    output_path,
                    index=False,
                    header=False
                )

                metrics["Output File"] = str(output_path)

            else:
                metrics = evaluate_numerical_pmivae(
                    incomplete_values,
                    original_values,
                    beta=beta,
                    seed=seed
                )

            metrics["Model"] = (
                "Original PMIVAE"
                if model_name == "original"
                else "Experimental PMIVAE"
            )

            results.append(metrics)

    return pd.DataFrame(results)


# Evaluate mean imputation as a baseline for numerical datasets
def evaluate_numerical_mean_imputation(
    incomplete_values,
    original_values
):
    missing_mask = np.isnan(incomplete_values)

    scaler = MinMaxScaler()
    scaled_values = scaler.fit_transform(incomplete_values)

    imputer = SimpleImputer(strategy="mean")
    imputed_scaled = imputer.fit_transform(scaled_values)

    imputed_values = scaler.inverse_transform(imputed_scaled)

    nrms = calculate_nrms(
        original_values,
        imputed_values,
        missing_mask
    )

    return {
        "NRMS": nrms,
        "Remaining Missing": np.isnan(imputed_values).sum(),
        "Observed Preserved": np.allclose(
            imputed_values[~missing_mask],
            incomplete_values[~missing_mask]
        )
    }


# Evaluate a numerical dataset using selected imputation methods
def evaluate_numerical_file(
    incomplete_path,
    original_path,
    seeds=(1, 21, 42, 100, 123),
    models=("mean", "original", "experimental")
):
    incomplete_path = Path(incomplete_path)
    original_path = Path(original_path)

    valid_models = {"mean", "original", "experimental"}

    if not models or set(models) - valid_models:
        raise ValueError("Invalid or empty model selection.")

    incomplete_values = pd.read_excel(
        incomplete_path, header=None
    ).to_numpy(dtype=float)

    original_values = pd.read_excel(
        original_path, header=None
    ).to_numpy(dtype=float)

    if incomplete_values.shape != original_values.shape:
        raise ValueError("Incomplete and original dataset shapes differ.")

    missing_mask = np.isnan(incomplete_values)
    observed_mask = ~missing_mask

    if not missing_mask.any():
        raise ValueError("The incomplete dataset has no missing values.")

    if np.isnan(original_values).any():
        raise ValueError("The original dataset contains missing values.")

    if not np.allclose(
        incomplete_values[observed_mask],
        original_values[observed_mask]
    ):
        raise ValueError("Observed values do not match the original dataset.")

    result = {
        "Dataset": incomplete_path.stem,
        "Missing Values": int(missing_mask.sum()),
        "Missing Percentage": missing_mask.mean() * 100
    }

    if "mean" in models:
        baseline = evaluate_numerical_mean_imputation(
            incomplete_values, original_values
        )
        result["Mean Imputation NRMS"] = baseline["NRMS"]

    pmivae_models = tuple(
        model for model in models
        if model in ("original", "experimental")
    )

    if pmivae_models:
        reproducibility = evaluate_numerical_reproducibility(
            incomplete_values,
            original_values,
            seeds=seeds,
            models=pmivae_models
        )

        summary = reproducibility.groupby("Model")["NRMS"].agg(
            ["mean", "std"]
        )

        for model_name in pmivae_models:
            label = (
                "Original PMIVAE"
                if model_name == "original"
                else "Experimental PMIVAE"
            )

            result[f"{label} Mean NRMS"] = summary.loc[
                label, "mean"
            ]
            result[f"{label} Std NRMS"] = summary.loc[
                label, "std"
            ]

        # Preserve individual NRMS values for each model and seed
        for _, run in reproducibility.iterrows():
            model_name = run["Model"]
            seed = int(run["Seed"])

            result[f"{model_name} Seed {seed} NRMS"] = run["NRMS"]

    if "original" in models and "experimental" in models:
        original_nrms = result["Original PMIVAE Mean NRMS"]
        experimental_nrms = result["Experimental PMIVAE Mean NRMS"]

        result["NRMS Reduction (%)"] = (
            (original_nrms - experimental_nrms)
            / original_nrms * 100
        )

    return result

# Evaluate numerical files with model selection and resumable checkpoints
def evaluate_numerical_folder(
    incomplete_dir,
    original_path,
    checkpoint_path,
    seeds=(1, 21, 42, 100, 123),
    models=("experimental",)
):
    incomplete_dir = Path(incomplete_dir)
    checkpoint_path = Path(checkpoint_path)

    files = sorted(incomplete_dir.glob("*.xlsx"))

    if not files:
        raise ValueError(
            f"No Excel files found in {incomplete_dir}"
        )

    checkpoint_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    if checkpoint_path.exists():
        results_df = pd.read_csv(checkpoint_path)

        expected_models = ",".join(models)
        expected_seeds = ",".join(map(str, seeds))

        if not (
            (results_df["Models"] == expected_models).all()
            and (results_df["Seeds"] == expected_seeds).all()
        ):
            raise ValueError(
                "Checkpoint model selection or seeds do not match."
            )

        completed = set(results_df["Dataset"])
    else:
        results_df = pd.DataFrame()
        completed = set()

    for index, file in enumerate(files, start=1):
        if file.stem in completed:
            print(f"[{index}/{len(files)}] Skipping {file.name}")
            continue

        print(f"[{index}/{len(files)}] Evaluating {file.name}")

        result = evaluate_numerical_file(
            incomplete_path=file,
            original_path=original_path,
            seeds=seeds,
            models=models
        )

        result["Models"] = ",".join(models)
        result["Seeds"] = ",".join(map(str, seeds))

        results_df = pd.concat(
            [results_df, pd.DataFrame([result])],
            ignore_index=True
        )

        results_df.to_csv(checkpoint_path, index=False)
        completed.add(file.stem)

    return results_df



# Impute a numerical dataset and save the completed data to Excel
def save_numerical_imputation(
    incomplete_path,
    original_path,
    output_path,
    beta=0.01,
    seed=None
):
    incomplete_path = Path(incomplete_path)
    original_path = Path(original_path)
    output_path = Path(output_path)

    incomplete_values = pd.read_excel(
        incomplete_path, header=None
    ).to_numpy(dtype=float)

    original_values = pd.read_excel(
        original_path, header=None
    ).to_numpy(dtype=float)

    if incomplete_values.shape != original_values.shape:
        raise ValueError("Dataset shapes do not match.")

    missing_mask = np.isnan(incomplete_values)

    if not missing_mask.any():
        raise ValueError("Dataset has no missing values.")

    if np.isnan(original_values).any():
        raise ValueError("Original dataset contains missing values.")

    if not np.allclose(
        incomplete_values[~missing_mask],
        original_values[~missing_mask]
    ):
        raise ValueError("Observed values do not match the original.")

    metrics, imputed_values = evaluate_numerical_pmivae(
        incomplete_values=incomplete_values,
        original_values=original_values,
        beta=beta,
        seed=seed,
        return_imputed=True
    )

    if not np.isfinite(imputed_values).all():
        raise ValueError("Imputed dataset contains non-finite values.")

    if not metrics["Observed Preserved"]:
        raise ValueError("Observed values were modified.")

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    pd.DataFrame(imputed_values).to_excel(
        output_path,
        index=False,
        header=False
    )

    return {
        "Dataset": incomplete_path.stem,
        "Seed": seed,
        "Beta": beta,
        "NRMS": metrics["NRMS"],
        "Missing Values Imputed": int(missing_mask.sum()),
        "Output File": str(output_path)
    }



# Validate a saved imputed dataset against its incomplete source
def validate_saved_numerical_imputation(
    incomplete_values,
    output_path
):
    output_path = Path(output_path)

    if not output_path.is_file():
        return False

    try:
        saved_values = pd.read_excel(
            output_path,
            header=None
        ).to_numpy(dtype=float)

        if saved_values.shape != incomplete_values.shape:
            return False

        if not np.isfinite(saved_values).all():
            return False

        observed_mask = ~np.isnan(incomplete_values)

        if not np.allclose(
            saved_values[observed_mask],
            incomplete_values[observed_mask]
        ):
            return False

        return True

    except (OSError, ValueError, ImportError):
        return False



# Evaluate and export all numerical imputations with seed-level checkpoints
def batch_numerical_imputation(
    numerical_data_dir,
    numerical_original_dir,
    output_dir,
    checkpoint_path,
    seeds=(1, 21, 42, 100, 123),
    beta=0.01
):
    numerical_data_dir = Path(numerical_data_dir)
    numerical_original_dir = Path(numerical_original_dir)
    output_dir = Path(output_dir)
    checkpoint_path = Path(checkpoint_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "Folder", "Dataset", "Seed", "Beta",
        "NRMS", "Output File"
    ]

    if checkpoint_path.exists():
        results = pd.read_csv(checkpoint_path)
        if not set(columns).issubset(results.columns):
            raise ValueError("Checkpoint has unexpected columns.")
        if results.duplicated(["Folder", "Dataset", "Seed"]).any():
            raise ValueError("Checkpoint contains duplicate runs.")
    else:
        results = pd.DataFrame(columns=columns)

    folders = sorted(
        folder for folder in numerical_data_dir.iterdir()
        if folder.is_dir()
    )

    for folder in folders:
        original_path = (
            numerical_original_dir / f"{folder.name}.xlsx"
        )

        if not original_path.is_file():
            raise FileNotFoundError(original_path)

        original_values = pd.read_excel(
            original_path, header=None
        ).to_numpy(dtype=float)

        for incomplete_path in sorted(folder.glob("*.xlsx")):
            incomplete_values = pd.read_excel(
                incomplete_path, header=None
            ).to_numpy(dtype=float)

            if incomplete_values.shape != original_values.shape:
                raise ValueError(
                    f"Shape mismatch: {incomplete_path}"
                )

            missing_mask = np.isnan(incomplete_values)

            if not missing_mask.any():
                raise ValueError(
                    f"No missing values: {incomplete_path}"
                )

            if np.isnan(original_values).any():
                raise ValueError(
                    f"Missing values in original: {original_path}"
                )

            if not np.allclose(
                incomplete_values[~missing_mask],
                original_values[~missing_mask]
            ):
                raise ValueError(
                    f"Observed values differ: {incomplete_path}"
                )

            for seed in seeds:
                output_path = (
                    output_dir
                    / folder.name
                    / incomplete_path.stem
                    / "experimental"
                    / f"seed_{seed}.xlsx"
                )

                matching = results[
                    (results["Folder"] == folder.name)
                    & (results["Dataset"] == incomplete_path.stem)
                    & (results["Seed"] == seed)
                ]

                recorded = (
                    len(matching) == 1
                    and np.isclose(
                        float(matching.iloc[0]["Beta"]),
                        beta
                    )
                    and Path(
                        matching.iloc[0]["Output File"]
                    ).resolve() == output_path.resolve()
                )

                if recorded and validate_saved_numerical_imputation(
                    incomplete_values, output_path
                ):
                    print(
                        f"Skipping {folder.name}/"
                        f"{incomplete_path.stem}, seed {seed}"
                    )
                    continue

                print(
                    f"Imputing {folder.name}/"
                    f"{incomplete_path.stem}, seed {seed}"
                )

                metrics, imputed_values = evaluate_numerical_pmivae(
                    incomplete_values=incomplete_values,
                    original_values=original_values,
                    beta=beta,
                    seed=seed,
                    return_imputed=True
                )

                if not np.isfinite(imputed_values).all():
                    raise ValueError("Non-finite imputed values.")

                if not metrics["Observed Preserved"]:
                    raise ValueError("Observed values changed.")

                output_path.parent.mkdir(
                    parents=True, exist_ok=True
                )

                pd.DataFrame(imputed_values).to_excel(
                    output_path, index=False, header=False
                )

                if not validate_saved_numerical_imputation(
                    incomplete_values, output_path
                ):
                    raise ValueError(
                        f"Saved file failed validation: {output_path}"
                    )

                new_record = {
                    "Folder": folder.name,
                    "Dataset": incomplete_path.stem,
                    "Seed": seed,
                    "Beta": beta,
                    "NRMS": metrics["NRMS"],
                    "Output File": str(output_path.resolve())
                }

                results = results[
                    ~(
                        (results["Folder"] == folder.name)
                        & (results["Dataset"] == incomplete_path.stem)
                        & (results["Seed"] == seed)
                    )
                ]

                # Append the result without concatenating an empty DataFrame
                if results.empty:
                    results = pd.DataFrame([new_record])
                else:
                    results = pd.concat(
                        [results, pd.DataFrame([new_record])],
                        ignore_index=True
                    )
                    
                results.to_csv(checkpoint_path, index=False)

    return results


# Run one unseeded experimental PMIVAE imputation per numerical dataset
# This workflow uses separate outputs and does not modify legacy seed-level results.
def batch_numerical_single_run(
    numerical_data_dir,
    numerical_original_dir,
    output_dir,
    checkpoint_path,
    beta=0.01,
    num_samples=200
):
    import os

    numerical_data_dir = Path(numerical_data_dir)
    numerical_original_dir = Path(numerical_original_dir)
    output_dir = Path(output_dir)
    checkpoint_path = Path(checkpoint_path)

    if not numerical_data_dir.is_dir():
        raise FileNotFoundError(numerical_data_dir)
    if not numerical_original_dir.is_dir():
        raise FileNotFoundError(numerical_original_dir)
    if beta == 1.0:
        raise ValueError("Single-run workflow requires experimental beta, not 1.0.")
    if num_samples < 1:
        raise ValueError("num_samples must be positive.")

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "Folder", "Dataset", "Beta", "Seed", "Epochs",
        "Latent Samples", "NRMS", "Runtime (seconds)",
        "Missing Values", "Output File"
    ]
    if checkpoint_path.exists():
        results = pd.read_csv(checkpoint_path)
        if not set(columns).issubset(results.columns):
            raise ValueError("Single-run checkpoint has unexpected columns.")
        if results.duplicated(["Folder", "Dataset"]).any():
            raise ValueError("Single-run checkpoint contains duplicate datasets.")
        if not (
            np.isclose(results["Beta"].to_numpy(dtype=float), beta).all()
            and results["Seed"].isna().all()
            and (results["Epochs"] == 200).all()
            and (results["Latent Samples"] == num_samples).all()
        ):
            raise ValueError("Checkpoint model settings do not match this run.")
    else:
        results = pd.DataFrame(columns=columns)

    folders = sorted(
        folder for folder in numerical_data_dir.iterdir() if folder.is_dir()
    )
    for folder in folders:
        original_path = numerical_original_dir / f"{folder.name}.xlsx"
        if not original_path.is_file():
            raise FileNotFoundError(original_path)
        original_values = pd.read_excel(
            original_path, header=None
        ).to_numpy(dtype=float)
        if not np.isfinite(original_values).all():
            raise ValueError(f"Invalid original dataset: {original_path}")

        for incomplete_path in sorted(folder.glob("*.xlsx")):
            incomplete_values = pd.read_excel(
                incomplete_path, header=None
            ).to_numpy(dtype=float)
            if incomplete_values.shape != original_values.shape:
                raise ValueError(f"Shape mismatch: {incomplete_path}")
            missing_mask = np.isnan(incomplete_values)
            if not missing_mask.any():
                raise ValueError(f"No missing values: {incomplete_path}")
            if not np.isfinite(incomplete_values[~missing_mask]).all():
                raise ValueError(f"Non-finite observed values: {incomplete_path}")
            if not np.allclose(
                incomplete_values[~missing_mask],
                original_values[~missing_mask]
            ):
                raise ValueError(f"Observed values differ: {incomplete_path}")

            output_path = output_dir / folder.name / f"{incomplete_path.stem}.xlsx"
            matching = results[
                (results["Folder"] == folder.name)
                & (results["Dataset"] == incomplete_path.stem)
            ]
            if len(matching) == 1:
                row = matching.iloc[0]
                recorded_path = Path(str(row["Output File"])).resolve()
                if recorded_path != output_path.resolve():
                    raise ValueError(f"Checkpoint output path mismatch: {incomplete_path}")
                if validate_saved_numerical_imputation(incomplete_values, output_path):
                    saved_values = pd.read_excel(
                        output_path, header=None
                    ).to_numpy(dtype=float)
                    saved_nrms = calculate_nrms(
                        original_values, saved_values, missing_mask
                    )
                    if np.isclose(
                        saved_nrms, float(row["NRMS"]), rtol=1e-10, atol=1e-12
                    ):
                        print(f"Skipping {folder.name}/{incomplete_path.stem}", flush=True)
                        continue

            print(f"Imputing {folder.name}/{incomplete_path.stem}", flush=True)
            metrics, imputed_values = evaluate_numerical_pmivae(
                incomplete_values=incomplete_values,
                original_values=original_values,
                beta=beta,
                seed=None,
                num_samples=num_samples,
                return_imputed=True
            )
            if not np.isfinite(imputed_values).all():
                raise ValueError(f"Non-finite imputed values: {incomplete_path}")
            if not metrics["Observed Preserved"]:
                raise ValueError(f"Observed values changed: {incomplete_path}")

            output_path.parent.mkdir(parents=True, exist_ok=True)
            temp_output_path = output_path.with_name(
                output_path.stem + ".partial.xlsx"
            )
            pd.DataFrame(imputed_values).to_excel(
                temp_output_path, index=False, header=False
            )
            if not validate_saved_numerical_imputation(
                incomplete_values, temp_output_path
            ):
                raise ValueError(f"Saved dataset validation failed: {temp_output_path}")
            os.replace(temp_output_path, output_path)

            new_record = {
                "Folder": folder.name,
                "Dataset": incomplete_path.stem,
                "Beta": beta,
                "Seed": None,
                "Epochs": 200,
                "Latent Samples": num_samples,
                "NRMS": metrics["NRMS"],
                "Runtime (seconds)": metrics["Runtime (seconds)"],
                "Missing Values": int(missing_mask.sum()),
                "Output File": str(output_path.resolve())
            }
            results = results[
                ~(
                    (results["Folder"] == folder.name)
                    & (results["Dataset"] == incomplete_path.stem)
                )
            ]
            results = pd.concat(
                [results, pd.DataFrame([new_record])], ignore_index=True
            ) if not results.empty else pd.DataFrame([new_record])

            temp_checkpoint_path = checkpoint_path.with_name(
                checkpoint_path.name + ".partial"
            )
            results.to_csv(temp_checkpoint_path, index=False)
            os.replace(temp_checkpoint_path, checkpoint_path)

    return results
