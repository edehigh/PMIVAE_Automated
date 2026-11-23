"""Resumable PMIVAE imputation using the original authors' PMIVAE class."""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer

from src.numerical_experiments import ExperimentalPMIVAE
from src.categorical_experiments import CategoricalPMIVAE
from src.categorical_preprocessing import encode_categorical_data, decode_categorical_data, normalize_categories
from src.mixed_preprocessing import preprocess_mixed_dataset, reconstruct_mixed_predictions
from src.mixed_experiments import train_mixed_pmivae, evaluate_mixed_imputation, calculate_mixed_baselines
from src.imputation_utils import calculate_nrms, preserve_observed_values
from src import vae_experimental
from src.mixed_column_config import mixed_column_config

BETA = 0.01
EPOCHS = 200
SAMPLES = 200
BATCH_SIZE = 32
HIDDEN = 10
LATENT = 2


def load_table(path):
    path = Path(path)
    if path.suffix.lower() == '.csv':
        return pd.read_csv(path, header=None)
    return pd.read_excel(path, header=None)


def save_table(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + '.partial' + path.suffix)
    if path.suffix.lower() == '.csv':
        data.to_csv(temporary, index=False, header=False)
    else:
        data.to_excel(temporary, index=False, header=False)
    os.replace(temporary, path)


def config(input_width):
    return vae_experimental.ConfigVAE(
        input_shape=(input_width,), epochs=EPOCHS, batch_size=BATCH_SIZE,
        neurons=[HIDDEN], latent_dimension=LATENT, optimizer='adam',
        loss='mean_squared_error', activation='relu',
        output_activation='sigmoid', verbose=0, beta=BETA
    )


def impute_numerical(incomplete, original=None):
    import tensorflow as tf
    values = incomplete.to_numpy(dtype=float)
    mask = np.isnan(values)
    if not mask.any():
        return incomplete.copy(), {'Missing Values': 0, 'NRMS': np.nan, 'Mean Imputation NRMS': np.nan}, {'pmivae': 0.0, 'baseline': 0.0, 'evaluation': 0.0}
    if np.any(~np.isfinite(values[~mask])):
        raise ValueError('Nonfinite observed values')
    if np.any(np.all(mask, axis=0)):
        raise ValueError('An entire numerical column is missing')
    pmivae_start = time.perf_counter()
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)
    tf.keras.backend.clear_session()
    model = ExperimentalPMIVAE(config(scaled.shape[1]), SAMPLES)
    model.fit(scaled)
    reconstructed = model.transform(scaled)
    result = scaler.inverse_transform(preserve_observed_values(scaled, reconstructed))
    result[~mask] = values[~mask]
    timings = {'pmivae': time.perf_counter() - pmivae_start, 'baseline': 0.0, 'evaluation': 0.0}
    metrics = {'Missing Values': int(mask.sum()), 'NRMS': np.nan, 'Mean Imputation NRMS': np.nan}
    if original is not None:
        actual = original.to_numpy(dtype=float)
        validate_reference(values, actual)
        evaluation_start = time.perf_counter()
        metrics['NRMS'] = float(calculate_nrms(actual, result, mask))
        timings['evaluation'] += time.perf_counter() - evaluation_start
        baseline_start = time.perf_counter()
        baseline_scaled = SimpleImputer(strategy='mean').fit_transform(scaled)
        baseline = scaler.inverse_transform(baseline_scaled)
        metrics['Mean Imputation NRMS'] = float(calculate_nrms(actual, baseline, mask))
        timings['baseline'] = time.perf_counter() - baseline_start
    return pd.DataFrame(result), metrics, timings


def impute_categorical(incomplete, original=None):
    import tensorflow as tf
    pmivae_start = time.perf_counter()
    encoded, encoder, mask, clean = encode_categorical_data(incomplete)
    if not mask.any():
        return clean.copy(), {'Missing Cells': 0, 'AE': np.nan, 'Mode Imputation AE': np.nan}, {'pmivae': 0.0, 'baseline': 0.0, 'evaluation': 0.0}
    tf.keras.backend.clear_session()
    model = CategoricalPMIVAE(config(encoded.shape[1]), SAMPLES)
    model.fit(encoded)
    predictions = model.transform(encoded)
    result = decode_categorical_data(predictions, encoder, mask, clean)
    timings = {'pmivae': time.perf_counter() - pmivae_start, 'baseline': 0.0, 'evaluation': 0.0}
    metrics = {'Missing Cells': int(mask.sum()), 'AE': np.nan, 'Mode Imputation AE': np.nan}
    if original is not None:
        actual = normalize_categories(original)
        validate_reference(clean.to_numpy(), actual.to_numpy())
        evaluation_start = time.perf_counter()
        metrics['AE'] = float(np.mean(result.to_numpy()[mask] == actual.to_numpy()[mask]))
        timings['evaluation'] += time.perf_counter() - evaluation_start
        baseline_start = time.perf_counter()
        baseline = clean.copy()
        for column in baseline.columns:
            modes = baseline[column].mode(dropna=True)
            if modes.empty:
                raise ValueError(f'No observed category in column {column}')
            baseline[column] = baseline[column].fillna(modes.iloc[0])
        metrics['Mode Imputation AE'] = float(np.mean(
            baseline.to_numpy()[mask] == actual.to_numpy()[mask]))
        timings['baseline'] = time.perf_counter() - baseline_start
    return result, metrics, timings


def impute_mixed(incomplete, name, original=None):
    if name not in mixed_column_config:
        raise ValueError(f'Mixed column mapping unavailable for {name}; add it to src/mixed_column_config.py')
    columns = mixed_column_config[name]
    pmivae_start = time.perf_counter()
    prepared = preprocess_mixed_dataset(incomplete, columns['categorical'], columns['numerical'])
    predictions = train_mixed_pmivae(prepared['combined_data'], beta=BETA, num_samples=SAMPLES)
    result = reconstruct_mixed_predictions(incomplete, predictions, prepared)
    n_missing = int(incomplete[columns['numerical']].isna().sum().sum())
    c_missing = int(incomplete[columns['categorical']].isna().sum().sum())
    timings = {'pmivae': time.perf_counter() - pmivae_start, 'baseline': 0.0, 'evaluation': 0.0}
    metrics = {'Numerical Missing': n_missing, 'Categorical Missing': c_missing,
               'Numerical NRMS': np.nan, 'Categorical AE': np.nan,
               'Mean NRMS': np.nan, 'Mode AE': np.nan}
    if original is not None:
        validate_reference(incomplete.to_numpy(), original.to_numpy())
        evaluation_start = time.perf_counter()
        metrics.update(evaluate_mixed_imputation(original, incomplete, result,
                       columns['numerical'], columns['categorical']))
        timings['evaluation'] = time.perf_counter() - evaluation_start
        baseline_start = time.perf_counter()
        metrics.update(calculate_mixed_baselines(original, incomplete,
                       columns['numerical'], columns['categorical']))
        timings['baseline'] = time.perf_counter() - baseline_start
    return result, metrics, timings


def validate_reference(incomplete, original):
    if incomplete.shape != original.shape:
        raise ValueError('Original and incomplete shapes differ')
    mask = pd.isna(incomplete)
    if np.any(pd.isna(original)):
        raise ValueError('Reference original contains missing values')
    if not np.array_equal(np.asarray(incomplete, dtype=object)[~mask],
                          np.asarray(original, dtype=object)[~mask]):
        # Numeric data may differ in representation while still equal.
        for a, b in zip(np.asarray(incomplete, dtype=object)[~mask], np.asarray(original, dtype=object)[~mask]):
            if a != b:
                raise ValueError('Observed data do not match reference original')


def valid_output(incomplete, output_path, kind):
    if not output_path.is_file():
        return False
    try:
        result = load_table(output_path)
        if result.shape != incomplete.shape or result.isna().any().any():
            return False
        mask = incomplete.notna().to_numpy()
        a, b = incomplete.to_numpy(dtype=object)[mask], result.to_numpy(dtype=object)[mask]
        if kind == 'numerical':
            return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-10, atol=1e-10))
        return bool(np.array_equal(a, b))
    except (OSError, ValueError, TypeError, ImportError):
        return False


def read_checkpoint(path):
    if path.is_file():
        return pd.read_csv(path)
    return pd.DataFrame()


def write_checkpoint(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.partial.csv')
    df.to_csv(temp, index=False)
    os.replace(temp, path)



def run_batch(kind, input_root, original_root, output_root, checkpoint_path, smallest_first=False):
    """Process each dataset once; resume by checking both checkpoint and saved output."""
    input_root, output_root = Path(input_root), Path(output_root)
    original_root = Path(original_root) if original_root else None
    checkpoint_path = Path(checkpoint_path)

    if not input_root.is_dir():
        raise FileNotFoundError(f'Input folder not found: {input_root}')

    files = sorted(
        p for p in input_root.rglob('*')
        if p.suffix.lower() in {'.xlsx', '.csv'}
        and not p.name.startswith('~$')
        and p.is_file()
    )

    if not files:
        raise ValueError(f'No CSV/XLSX files found under {input_root}')

    if smallest_first:
        files.sort(key=lambda p: (p.stat().st_size, str(p).lower()))
        print('Processing files from smallest to largest (by file size).', flush=True)

    checkpoint = read_checkpoint(checkpoint_path)

    for number, source in enumerate(files, 1):
        relative = source.relative_to(input_root)
        folder = relative.parts[0] if len(relative.parts) > 1 else source.stem.split('_')[0]
        output = output_root / relative

        if output.resolve() == source.resolve():
            raise ValueError('Output directory must differ from input directory')

        if kind == 'mixed':
            key_columns = ('Dataset', 'File')
            key = (folder, source.name)
        elif kind == 'categorical':
            key_columns = ('Dataset Key',)
            key = (f'{folder}/{source.name}',)
        else:
            key_columns = ('Folder', 'Dataset')
            key = (folder, source.stem)

        if all(c in checkpoint.columns for c in key_columns):
            selection = pd.Series(True, index=checkpoint.index)

            for column, value in zip(key_columns, key):
                selection &= checkpoint[column].astype(str).eq(str(value))

            existing = checkpoint.loc[selection]
        else:
            selection = pd.Series(False, index=checkpoint.index)
            existing = checkpoint.iloc[0:0]

        try:
            incomplete = load_table(source)

            completed = (
                len(existing) == 1
                and (
                    'Status' not in existing.columns
                    or existing.iloc[0]['Status'] == 'Completed'
                )
                and (
                    'Beta' not in existing.columns
                    or np.isclose(float(existing.iloc[0]['Beta']), BETA)
                )
            )

            if completed and valid_output(incomplete, output, kind):
                print(f'[{number}/{len(files)}] SKIP {relative}', flush=True)
                continue

            original = None

            if original_root:
                candidates = [
                    original_root / f'{folder}.xlsx',
                    original_root / f'{folder}.csv',
                    original_root / folder / f'{folder}.xlsx',
                    original_root / folder / f'{folder}.csv'
                ]

                original_path = next(
                    (p for p in candidates if p.is_file()), None
                )

                if original_path is not None:
                    original = load_table(original_path)

            print(f'[{number}/{len(files)}] IMPUTE {relative}', flush=True)

            start = time.perf_counter()

            if kind == 'numerical':
                result, metrics, timings = impute_numerical(incomplete, original)
            elif kind == 'categorical':
                result, metrics, timings = impute_categorical(incomplete, original)
            else:
                result, metrics, timings = impute_mixed(incomplete, folder, original)

            if result.isna().any().any():
                raise ValueError('Imputed dataset still contains missing values')

            if not valid_observed(incomplete, result, kind):
                raise ValueError('Observed values changed')

            save_table(result, output)

            if not valid_output(incomplete, output, kind):
                raise ValueError('Saved file failed validation')

            elapsed = time.perf_counter() - start

            record = dict(zip(key_columns, key))
            record.update(metrics)

            record.update({
                'Folder': folder,
                'Dataset': source.stem if kind != 'mixed' else folder,
                'File': source.name,
                'Dataset Key': f'{folder}/{source.name}',
                'Beta': BETA,
                'Epochs': EPOCHS,
                'Latent Samples': SAMPLES,
                'Batch Size': BATCH_SIZE,
                'Hidden Units': HIDDEN,
                'Latent Dimension': LATENT,
                'Optimizer': 'Adam',
                'PMIVAE Runtime (seconds)': timings['pmivae'],
                'Baseline Runtime (seconds)': timings['baseline'],
                'Evaluation Runtime (seconds)': timings['evaluation'],
                'Total Runtime (seconds)': elapsed,
                'Remaining Missing': 0,
                'Observed Preserved': True,
                'Output File': str(output.resolve()),
                'Status': 'Completed',
                'Error': ''
            })

            print(
                f"    DONE | PMIVAE: {timings['pmivae']:.2f}s "
                f"| Baseline: {timings['baseline']:.2f}s "
                f"| Total: {elapsed:.2f}s",
                flush=True
            )

        except Exception as error:
            record = dict(zip(key_columns, key))

            record.update({
                'Folder': folder,
                'Dataset': source.stem if kind != 'mixed' else folder,
                'File': source.name,
                'Dataset Key': f'{folder}/{source.name}',
                'Beta': BETA,
                'Epochs': EPOCHS,
                'Latent Samples': SAMPLES,
                'Output File': str(output.resolve()),
                'Status': 'Failed',
                'Error': f'{type(error).__name__}: {error}'
            })

            print(f'    FAILED: {record["Error"]}', flush=True)

        # Replace any previous record and preserve all checkpoint columns.
        checkpoint = checkpoint.loc[~selection].copy()

        for column in record:
            if column not in checkpoint.columns:
                checkpoint[column] = pd.NA

        checkpoint.loc[len(checkpoint)] = pd.Series(record)

        write_checkpoint(checkpoint, checkpoint_path)

    print(f'Finished {kind}: {len(files)} input files; checkpoint: {checkpoint_path}')
    return checkpoint


def valid_observed(incomplete, result, kind):
    if incomplete.shape != result.shape:
        return False
    mask = incomplete.notna().to_numpy()
    a = incomplete.to_numpy(dtype=object)[mask]
    b = result.to_numpy(dtype=object)[mask]
    if kind == 'numerical':
        return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-10, atol=1e-10))
    return bool(np.array_equal(a, b))
