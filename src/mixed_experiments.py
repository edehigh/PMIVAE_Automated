
# Train and evaluate experimental PMIVAE on mixed datasets
import numpy as np
import tensorflow as tf

from src import vae_experimental
from src.categorical_experiments import CategoricalPMIVAE
from src.numerical_experiments import calculate_nrms


def train_mixed_pmivae(
    combined_data,
    beta=0.01,
    num_samples=200
):
    if not isinstance(combined_data, np.ndarray):
        raise TypeError("Combined data must be a NumPy array.")

    tf.keras.backend.clear_session()

    config = vae_experimental.ConfigVAE(
        input_shape=(combined_data.shape[1],),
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

    model.fit(combined_data)
    predictions = model.transform(combined_data)

    return predictions


# Evaluate numerical and categorical imputation accuracy separately
def evaluate_mixed_imputation(
    original,
    incomplete,
    imputed,
    numerical_columns,
    categorical_columns
):
    if not (
        original.shape == incomplete.shape == imputed.shape
    ):
        raise ValueError("Dataset shapes must match.")

    numerical_mask = incomplete[numerical_columns].isna().to_numpy()
    categorical_mask = incomplete[categorical_columns].isna().to_numpy()

    numerical_nrms = None
    categorical_ae = None

    if numerical_mask.any():
        numerical_nrms = calculate_nrms(
            original[numerical_columns].to_numpy(dtype=float),
            imputed[numerical_columns].to_numpy(dtype=float),
            numerical_mask
        )

    if categorical_mask.any():
        actual = original[categorical_columns].to_numpy()[categorical_mask]
        predicted = imputed[categorical_columns].to_numpy()[categorical_mask]

        categorical_ae = np.mean(predicted == actual)

    return {
        "Numerical Missing": int(numerical_mask.sum()),
        "Categorical Missing": int(categorical_mask.sum()),
        "Numerical NRMS": numerical_nrms,
        "Categorical AE": categorical_ae,
        "Remaining Missing": int(imputed.isna().sum().sum())
    }



# Run PMIVAE imputation and evaluation for one mixed-data file
from pathlib import Path
import pandas as pd

from src.mixed_preprocessing import (
    preprocess_mixed_dataset,
    reconstruct_mixed_predictions
)

def run_single_mixed_experiment(
    dataset_name,
    incomplete_path,
    original_data,
    column_config,
    output_dir
):
    incomplete_path = Path(incomplete_path)
    output_dir = Path(output_dir)

    incomplete_data = pd.read_excel(
        incomplete_path,
        header=None
    )

    categorical_columns = column_config["categorical"]
    numerical_columns = column_config["numerical"]

    if incomplete_data.shape != original_data.shape:
        raise ValueError(
            f"Shape mismatch for {incomplete_path.name}"
        )

    preprocessed = preprocess_mixed_dataset(
        data=incomplete_data,
        categorical_columns=categorical_columns,
        numerical_columns=numerical_columns
    )

    predictions = train_mixed_pmivae(
        combined_data=preprocessed["combined_data"]
    )

    imputed_data = reconstruct_mixed_predictions(
        incomplete_data=incomplete_data,
        predictions=predictions,
        preprocessed=preprocessed
    )

    evaluation = evaluate_mixed_imputation(
        original=original_data,
        incomplete=incomplete_data,
        imputed=imputed_data,
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns
    )

    # Calculate baseline metrics and include them in the experiment results
    baselines = calculate_mixed_baselines(
        original=original_data,
        incomplete=incomplete_data,
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns
    )

    evaluation.update(baselines)

    if evaluation["Remaining Missing"] != 0:
        raise ValueError(
            f"Imputation incomplete for {incomplete_path.name}"
        )

    observed_mask = incomplete_data.notna()

    if not imputed_data.where(observed_mask).equals(
        incomplete_data.where(observed_mask)
    ):
        raise ValueError(
            f"Observed values changed for {incomplete_path.name}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / incomplete_path.name

    imputed_data.to_excel(
        output_path,
        index=False,
        header=False
    )

    return {
        "Dataset": dataset_name,
        "File": incomplete_path.name,
        **evaluation,
        "Status": "Completed"
    }


# Record or update a completed mixed-data experiment in the checkpoint
def update_mixed_checkpoint(result, checkpoint_path):
    checkpoint_path = Path(checkpoint_path)

    if checkpoint_path.exists():
        checkpoint = pd.read_csv(checkpoint_path)
    else:
        checkpoint = pd.DataFrame(columns=result.keys())

    existing = (
        (checkpoint["Dataset"] == result["Dataset"]) &
        (checkpoint["File"] == result["File"])
    )

    checkpoint = checkpoint.loc[~existing].copy()

    new_record = pd.DataFrame([result])

    if checkpoint.empty:
        checkpoint = new_record
    else:
        checkpoint = pd.concat(
            [checkpoint, new_record],
            ignore_index=True
        )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.to_csv(checkpoint_path, index=False)

    return checkpoint


# Calculate mean and mode imputation baselines for mixed datasets
def calculate_mixed_baselines(
    original,
    incomplete,
    numerical_columns,
    categorical_columns
):
    mean_nrms = None
    mode_ae = None

    numerical_missing = incomplete[numerical_columns].isna()

    if numerical_missing.to_numpy().any():
        numerical_data = incomplete[numerical_columns].copy()

        for column in numerical_columns:
            numerical_data[column] = numerical_data[column].fillna(
                numerical_data[column].mean()
            )

        mean_nrms = calculate_nrms(
            original[numerical_columns].to_numpy(dtype=float),
            numerical_data.to_numpy(dtype=float),
            numerical_missing.to_numpy()
        )

    categorical_missing = incomplete[categorical_columns].isna()

    if categorical_missing.to_numpy().any():
        categorical_data = incomplete[categorical_columns].copy()

        for column in categorical_columns:
            modes = categorical_data[column].mode(dropna=True)

            if not modes.empty:
                categorical_data[column] = categorical_data[column].fillna(
                    modes.iloc[0]
                )

        mask = categorical_missing.to_numpy()

        actual = original[categorical_columns].to_numpy()[mask]
        predicted = categorical_data.to_numpy()[mask]

        mode_ae = float(np.mean(predicted == actual))

    return {
        "Mean NRMS": mean_nrms,
        "Mode AE": mode_ae
    }


# Process mixed-data experiments with checkpoint-based resumption
def run_mixed_batch(
    dataset_name,
    original_data,
    column_config,
    input_dir,
    output_dir,
    checkpoint_path,
    max_files=None
):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    checkpoint_path = Path(checkpoint_path)

    files = sorted(input_dir.glob("*.xlsx"))

    if checkpoint_path.exists():
        checkpoint = pd.read_csv(checkpoint_path)
    else:
        checkpoint = pd.DataFrame()

    completed = set()

    if not checkpoint.empty:
        completed = set(
            zip(
                checkpoint.loc[
                    checkpoint["Status"] == "Completed", "Dataset"
                ],
                checkpoint.loc[
                    checkpoint["Status"] == "Completed", "File"
                ]
            )
        )

    processed = 0

    for file_path in files:
        output_path = output_dir / file_path.name

        if (
            (dataset_name, file_path.name) in completed
            and output_path.exists()
        ):
            print(f"Skipping completed: {file_path.name}")
            continue

        if max_files is not None and processed >= max_files:
            break

        print(f"\nProcessing: {file_path.name}")

        result = run_single_mixed_experiment(
            dataset_name=dataset_name,
            incomplete_path=file_path,
            original_data=original_data,
            column_config=column_config,
            output_dir=output_dir
        )
        
        # Save the completed experiment to the checkpoint
        update_mixed_checkpoint(result, checkpoint_path)

        completed.add((dataset_name, file_path.name))
        processed += 1

        print(f"Checkpoint updated: {file_path.name}")

# Record completed experiments while preserving existing checkpoint records
def update_mixed_checkpoint(result, checkpoint_path):
    checkpoint_path = Path(checkpoint_path)

    if checkpoint_path.exists():
        checkpoint = pd.read_csv(checkpoint_path)
    else:
        checkpoint = pd.DataFrame(columns=result.keys())

    existing = (
        (checkpoint["Dataset"] == result["Dataset"]) &
        (checkpoint["File"] == result["File"])
    )

    checkpoint = checkpoint.loc[~existing].copy()
    checkpoint = checkpoint.reset_index(drop=True)

    if checkpoint.empty:
        checkpoint = pd.DataFrame([result])
    else:
        checkpoint = pd.DataFrame(
            [*checkpoint.to_dict("records"), result],
            columns=checkpoint.columns
    )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.to_csv(checkpoint_path, index=False)

    return checkpoint