
# Preprocess and reconstruct mixed numerical and categorical datasets
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.categorical_preprocessing import encode_categorical_data


def split_mixed_attributes(data, categorical_columns, numerical_columns):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input data must be a Pandas DataFrame.")

    categorical_columns = list(categorical_columns)
    numerical_columns = list(numerical_columns)

    all_columns = categorical_columns + numerical_columns

    if len(all_columns) != len(set(all_columns)):
        raise ValueError("Attribute lists contain duplicate columns.")

    if set(all_columns) != set(data.columns):
        raise ValueError(
            "Categorical and numerical columns must cover "
            "all dataset columns exactly once."
        )

    categorical_data = data[categorical_columns].copy()
    numerical_data = data[numerical_columns].copy()

    categorical_data = categorical_data.apply(
        lambda col: col.map(
            lambda value: value.strip()
            if isinstance(value, str)
            else value
        )
    )

    return numerical_data, categorical_data


# Scale numerical attributes while preserving missing values
def scale_numerical_attributes(numerical_data):
    scaler = MinMaxScaler()

    scaled_values = scaler.fit_transform(
        numerical_data.astype(float)
    )

    scaled_data = pd.DataFrame(
        scaled_values,
        index=numerical_data.index,
        columns=numerical_data.columns
    )

    return scaled_data, scaler


# Combine numerical and encoded categorical attributes
def combine_mixed_attributes(scaled_numerical, encoded_categorical):
    numerical_array = scaled_numerical.to_numpy(dtype=float)
    categorical_array = np.asarray(encoded_categorical, dtype=float)

    if numerical_array.shape[0] != categorical_array.shape[0]:
        raise ValueError(
            "Numerical and categorical data must have the same number of rows."
        )

    combined_data = np.hstack([
        numerical_array,
        categorical_array
    ])

    return combined_data


# Restore numerical attributes to their original scales
def inverse_scale_numerical_attributes(
    imputed_numerical, scaler, columns, index
):
    restored_values = scaler.inverse_transform(
        np.asarray(imputed_numerical, dtype=float)
    )

    restored_data = pd.DataFrame(
        restored_values,
        columns=columns,
        index=index
    )

    return restored_data


# Reconstruct the dataset while preserving observed values
def reconstruct_mixed_dataset(
    incomplete_data,
    restored_numerical,
    decoded_categorical
):
    reconstructed = incomplete_data.copy()

    for column in restored_numerical.columns:
        missing_mask = incomplete_data[column].isna()

        reconstructed.loc[missing_mask, column] = (
            restored_numerical.loc[missing_mask, column]
        )

    for column in decoded_categorical.columns:
        missing_mask = incomplete_data[column].isna()

        reconstructed.loc[missing_mask, column] = (
            decoded_categorical.loc[missing_mask, column]
        )

    return reconstructed


# Prepare mixed data for PMIVAE training
def preprocess_mixed_dataset(
    data, categorical_columns, numerical_columns
):
    numerical_data, categorical_data = split_mixed_attributes(
        data,
        categorical_columns=categorical_columns,
        numerical_columns=numerical_columns
    )

    scaled_numerical, numerical_scaler = scale_numerical_attributes(
        numerical_data
    )

    (
        encoded_categorical,
        categorical_encoder,
        categorical_mask,
        clean_categorical
    ) = encode_categorical_data(categorical_data)

    combined_data = combine_mixed_attributes(
        scaled_numerical,
        encoded_categorical
    )

    return {
        "combined_data": combined_data,
        "numerical_data": numerical_data,
        "categorical_data": categorical_data,
        "numerical_scaler": numerical_scaler,
        "categorical_encoder": categorical_encoder,
        "categorical_mask": categorical_mask,
        "clean_categorical": clean_categorical,
        "numerical_feature_count": scaled_numerical.shape[1]
    }


# Reconstruct a mixed dataset from PMIVAE predictions
from src.categorical_preprocessing import decode_categorical_data

def reconstruct_mixed_predictions(incomplete_data, predictions, preprocessed):
    numerical_count = preprocessed["numerical_feature_count"]

    predicted_numerical = predictions[:, :numerical_count]
    predicted_categorical = predictions[:, numerical_count:]

    numerical_data = preprocessed["numerical_data"]
    categorical_data = preprocessed["categorical_data"]

    restored_numerical = inverse_scale_numerical_attributes(
        predicted_numerical,
        preprocessed["numerical_scaler"],
        columns=numerical_data.columns,
        index=numerical_data.index
    )

    decoded_categorical = decode_categorical_data(
        predicted_categorical,
        preprocessed["categorical_encoder"],
        preprocessed["categorical_mask"],
        preprocessed["clean_categorical"]
    )

    decoded_categorical = pd.DataFrame(
        decoded_categorical,
        index=categorical_data.index,
        columns=categorical_data.columns
    )

    return reconstruct_mixed_dataset(
        incomplete_data=incomplete_data,
        restored_numerical=restored_numerical,
        decoded_categorical=decoded_categorical
    )