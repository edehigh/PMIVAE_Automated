import numpy as np


def preserve_observed_values(original, reconstructed):
    """Replace only missing values with reconstructed values."""
    if original.shape != reconstructed.shape:
        raise ValueError("Original and reconstructed shapes must match.")

    return np.where(np.isnan(original), reconstructed, original)


def calculate_nrms(original, imputed, missing_mask):
    """Calculate NRMS at originally missing numerical positions."""
    actual = original[missing_mask]
    predicted = imputed[missing_mask]

    if actual.size == 0:
        raise ValueError("No missing positions were selected.")

    numerator = np.linalg.norm(predicted - actual)
    denominator = np.linalg.norm(actual)

    if denominator == 0:
        raise ValueError("NRMS denominator is zero.")

    return numerator / denominator


def calculate_ae(original, imputed, missing_mask):
    """Calculate categorical accuracy at originally missing positions."""
    actual = original[missing_mask]
    predicted = imputed[missing_mask]

    if actual.size == 0:
        raise ValueError("No missing positions were selected.")

    return np.mean(actual == predicted)