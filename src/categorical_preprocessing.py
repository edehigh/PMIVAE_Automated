# Prepare categorical datasets for PMIVAE using one-hot encoding
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


def normalize_categories(data):
    return data.apply(
        lambda col: col.map(
            lambda value: value.strip()
            if isinstance(value, str) else value
        )
    )


def encode_categorical_data(data):
    clean_data = normalize_categories(data)

    missing_mask = clean_data.isna().to_numpy()

    # Identify categories using all observed values in each column
    categories = []

    for col in clean_data.columns:
        observed = clean_data[col].dropna().unique()

        if len(observed) == 0:
            raise ValueError(
                f"Column {col} contains only missing values."
            )

        categories.append(sorted(observed.tolist()))

    encoder = OneHotEncoder(
        categories=categories,
        handle_unknown="ignore",
        sparse_output=False
    )

    # Fit the encoder without using missing values
    filled_data = clean_data.fillna({
        col: categories[i][0]
        for i, col in enumerate(clean_data.columns)
    })

    encoder.fit(filled_data)

    encoded_data = encoder.transform(clean_data).astype(float)

    # Restore missing values in their one-hot indicator groups
    start = 0

    for col, column_categories in enumerate(encoder.categories_):
        end = start + len(column_categories)

        encoded_data[missing_mask[:, col], start:end] = np.nan

        start = end

    return encoded_data, encoder, missing_mask, clean_data


# Validate categorical encoding and observed-value preservation
def validate_categorical_encoding(data):
    encoded, encoder, missing_mask, clean_data = (
        encode_categorical_data(data)
    )

    decoded = encoder.inverse_transform(
        np.nan_to_num(encoded, nan=0.0)
    )

    observed_mask = ~missing_mask

    mismatches = np.sum(
        decoded[observed_mask]
        != clean_data.to_numpy()[observed_mask]
    )

    expected_missing = sum(
        missing_mask[:, i].sum() * len(categories)
        for i, categories in enumerate(encoder.categories_)
    )

    actual_missing = np.isnan(encoded).sum()

    return {
        "rows": len(data),
        "original_columns": data.shape[1],
        "encoded_columns": encoded.shape[1],
        "missing_cells": int(missing_mask.sum()),
        "encoded_missing_indicators": int(actual_missing),
        "missing_mapping_valid": actual_missing == expected_missing,
        "observed_mismatches": int(mismatches),
        "observed_values_preserved": mismatches == 0
    }


# Decode categorical predictions and preserve originally observed values
def decode_categorical_data(
    imputed_encoded,
    encoder,
    missing_mask,
    original_data
):
    imputed_encoded = np.asarray(imputed_encoded, dtype=float)

    expected_shape = (
        original_data.shape[0],
        sum(len(c) for c in encoder.categories_)
    )

    if imputed_encoded.shape != expected_shape:
        raise ValueError(
            f"Expected encoded shape {expected_shape}, "
            f"received {imputed_encoded.shape}."
        )

    if missing_mask.shape != original_data.shape:
        raise ValueError("Missing-value mask shape does not match.")

    if not np.isfinite(imputed_encoded).all():
        raise ValueError("Predictions contain NaN or infinite values.")

    decoded = np.empty(original_data.shape, dtype=object)

    start = 0

    for col, categories in enumerate(encoder.categories_):
        end = start + len(categories)

        category_indices = np.argmax(
            imputed_encoded[:, start:end],
            axis=1
        )

        decoded[:, col] = categories[category_indices]

        start = end

    decoded[~missing_mask] = original_data.to_numpy()[~missing_mask]

    return pd.DataFrame(
        decoded,
        index=original_data.index,
        columns=original_data.columns
    )