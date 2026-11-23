# PMIVAE Automated Data Imputation Pipeline

An automated extension of the **PMIVAE-Project** for batch imputation of numerical, categorical, and mixed datasets. Three Jupyter notebooks discover incomplete CSV/Excel files, run PMIVAE, save imputed datasets, and maintain per-dataset checkpoint records. The project retains the original authors' PMIVAE implementation (`authors_code/pmivae/pmi.py`) and the experimental β-VAE (`src/vae_experimental.py`).

## Project structure

```text
PMIVAE_Automated/
├── numerical_imputation.ipynb
├── categorical_imputation.ipynb
├── mixed_imputation.ipynb
├── requirements.txt
├── README.md
├── authors_code/
│   ├── __init__.py
│   └── pmivae/
│       ├── __init__.py
│       ├── pmi.py
│       └── vae.py
├── src/
│   ├── __init__.py
│   ├── automated_batch.py
│   ├── vae_experimental.py
│   ├── numerical_experiments.py
│   ├── categorical_experiments.py
│   ├── mixed_experiments.py
│   ├── categorical_preprocessing.py
│   ├── mixed_preprocessing.py
│   ├── mixed_column_config.py
│   └── imputation_utils.py
├── data/                          # User-supplied; not bundled
│   ├── numerical/
│   │   └── <dataset_name>/
│   │       └── <incomplete_file>.xlsx
│   ├── categorical/
│   │   └── <dataset_name>/
│   │       └── <incomplete_file>.xlsx
│   ├── mixed/
│   │   └── <dataset_name>/
│   │       └── <incomplete_file>.xlsx
│   └── original/                  # Optional complete reference datasets
│       ├── numerical/
│       │   └── <dataset_name>.xlsx
│       ├── categorical/
│       │   └── <dataset_name>.xlsx
│       └── mixed/
│           └── <dataset_name>.xlsx
├── results/                       # Created automatically during execution
│   └── single_run/
│       ├── imputed/
│       │   ├── numerical/
│       │   ├── categorical/
│       │   └── mixed/
│       ├── numerical_checkpoint.csv
│       ├── categorical_checkpoint.csv
│       └── mixed_checkpoint.csv
└── .venv/                         # Local virtual environment; not bundled
```

The `data/`, `results/`, and `.venv/` entries show the expected local working layout; they are not necessarily present in the distributed ZIP. Incomplete datasets may also be CSV files. Imputed files retain the input filenames and relative subfolder structure.

## Setup (Windows / VS Code)

1. Extract the project and open the **`PMIVAE_Automated`** folder in VS Code (**File → Open Folder**). Open a PowerShell terminal (**Terminal → New Terminal**).
2. Check for Python 3.11 and create a virtual environment (once only):

   ```powershell
   py -3.11 --version
   py -3.11 -m venv .venv
   ```

3. Activate the environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell reports that script execution is disabled, run the following **in the current terminal**, then activate again:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   ```

   The prompt should show `(.venv)`. The execution-policy change applies only to the current PowerShell process.

4. Install dependencies (once, while the environment is active):

   ```powershell
   python -m pip install -r requirements.txt
   ```

   TensorFlow and the other required libraries are specified in `requirements.txt`.

5. Open a notebook, select **Select Kernel → Python Environments**, and choose the interpreter inside `.venv`.

On later sessions, activate the existing `.venv` again; do not recreate it.

## Prepare the datasets

- Place incomplete files under `data/numerical/<dataset_name>/`, `data/categorical/<dataset_name>/`, or `data/mixed/<dataset_name>/`. Supported formats are `.xlsx` and `.csv`.
- Extract any source dataset ZIP archives before running the notebooks.
- **Mixed-data folder names must match the dataset keys in `src/mixed_column_config.py`.** Individual file names can vary.
- To calculate accuracy metrics and traditional-imputation baselines, place the corresponding complete original datasets under `data/original/<type>/<dataset_name>.xlsx` (or `.csv`). The notebook can still generate imputed outputs without these references, but reference-dependent metrics will be unavailable.

## Run the notebooks

Open and run whichever notebook matches the dataset type:

| Notebook | Input type | Processing order |
| --- | --- | --- |
| `numerical_imputation.ipynb` | Numerical | Default discovered-file order |
| `categorical_imputation.ipynb` | Categorical | Smallest file first |
| `mixed_imputation.ipynb` | Mixed numerical/categorical | Smallest file first |

Check the notebook's `PROJECT_ROOT` and input/output paths, then choose **Run All**. Smallest-first sorting is based on **file size in bytes**, not row count, column count, or predicted training time. It is controlled by the `smallest_first` argument in `src/automated_batch.py`.

Progress appears in the notebook output, including the dataset counter and `IMPUTE`, `DONE`, `SKIP`, or `FAILED` messages. Progress is reported per file, not necessarily per training epoch.

## Fixed PMIVAE configuration

| Parameter | Value |
| --- | --- |
| β | `0.01` |
| Training epochs | `200` |
| Latent samples | `200` |
| Batch size | `32` |
| Hidden units | `10` |
| Latent dimension | `2` |
| Optimizer | Adam |

These settings are unchanged across numerical, categorical, and mixed experiments. Each notebook performs **one run per dataset**, not the separate five-seed reproducibility experiments.

## Accuracy and baseline metrics

When a matching complete original dataset is available, the pipeline evaluates imputed values **at positions missing in the input**:

| Dataset type | PMIVAE evaluation | Traditional baseline |
| --- | --- | --- |
| Numerical | NRMS | `Mean Imputation NRMS` |
| Categorical | AE | `Mode Imputation AE` |
| Mixed | Numerical NRMS and categorical AE | `Mean NRMS` and `Mode AE` |

Baseline computations do not alter PMIVAE training or the generated imputed values. If a complete original reference is missing, the corresponding evaluation and baseline metrics are left unavailable.

## Runtime measurements

Each completed checkpoint record includes these columns, measured in seconds:

| Checkpoint column | Meaning |
| --- | --- |
| `PMIVAE Runtime (seconds)` | PMIVAE preprocessing, model training, and imputation |
| `Baseline Runtime (seconds)` | Mean/mode baseline computation and its metric |
| `Evaluation Runtime (seconds)` | Evaluation of PMIVAE accuracy against the original dataset |
| `Total Runtime (seconds)` | Elapsed processing time, including validation and saving the imputed output |

The component timings are measured separately. Their sum may be less than the total because validation and file I/O also take time. Baseline and evaluation time do **not** count toward PMIVAE runtime. Baseline/evaluation timings are zero when their reference data is unavailable.

## Outputs, checkpoints, and resuming

- Imputed files are saved to `results/single_run/imputed/<type>/`, preserving the input's relative folder and filename.
- Checkpoints are saved as `results/single_run/numerical_checkpoint.csv`, `categorical_checkpoint.csv`, and `mixed_checkpoint.csv`.
- The checkpoint is updated after each attempted file, recording dataset identifiers, metrics (when available), runtime, status, and any error message.
- Successfully completed files are skipped on subsequent runs **only if** their checkpoint record matches and the saved output passes validation (shape, missing values, and preservation of observed entries).
- Failed datasets are recorded as `Failed`, and processing continues to the next file.
- The checkpoint update in `src/automated_batch.py` replaces an existing record for the same dataset and appends the new record using DataFrame row assignment rather than `pd.concat()`, avoiding the previously reported concatenation warning.
- To rerun everything from scratch, use fresh checkpoint and output folders (or move the old ones elsewhere first). Existing checkpoint rows are not retroactively recalculated.

## Notes and limitations

- Input datasets and `.venv` are excluded from the distributed project; the environment can be recreated using `requirements.txt`.
- An entirely missing column, an invalid mixed-data column mapping, or another processing error may cause a dataset to fail; the error is logged rather than silently changing the algorithm.
- TensorFlow may emit compatibility/deprecation warnings from legacy code. A warning alone does not indicate that imputation failed; inspect the checkpoint status and any exception messages.
- The packaged code has not been verified by a full end-to-end TensorFlow run in this environment. Run one dataset first to confirm your local installation and checkpoint output.
