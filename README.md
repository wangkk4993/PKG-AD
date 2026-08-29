# PKG-AD: Reference Implementation

This repository provides a **reference implementation of the main computational workflow** of:

> **Process-Knowledge-Guided Anomaly Detection for Digital-Twin-Empowered Industrial Control Systems under Anomalous-Data Scarcity**

The repository is intended to improve methodological transparency by exposing the core PKG-AD pipeline. It does **not** redistribute industrial or public benchmark datasets and does not include proprietary FCCU digital-twin assets.

## What is included

The implementation follows the main stages described in the manuscript:

1. **Normal-data preprocessing**
   - chronological 80:20 split before window construction;
   - feature-wise min-max scaling fitted only on the normal training subset;
   - sliding windows with default length `L=64` and stride `1`.

2. **Representative auxiliary abnormal responses**
   - constant bias;
   - gradual drift;
   - structured false-data manipulation.

   These perturbation utilities are provided only as a reference interface for workflow demonstration. The example configuration is illustrative and is not a dataset-specific experimental configuration.

3. **Process-informed prior construction**
   - random-forest relevance;
   - Fisher discriminability;
   - temporal consistency based on first-order transition discrepancy;
   - fusion coefficients `(alpha, beta, gamma) = (0.3, 0.5, 0.2)`;
   - five importance levels with proportions `(20%, 25%, 25%, 15%, 15%)`;
   - prior multipliers `(1.6, 1.2, 0.8, 0.4, 0.1)`.

4. **Multi-stage process-knowledge-guided learning**
   - input-level prior weighting (IW);
   - representation-level prior-guided attention weighting (AW);
   - objective-level prior-weighted reconstruction loss (EW).

5. **Normal-only detector training and detection**
   - Adam optimizer;
   - validation-loss-based early stopping;
   - threshold calibration using only normal validation data;
   - overlap-based point-level anomaly scoring;
   - strict point-level F1, Recall, AUPRC, and FAR;
   - auxiliary variable-level contribution calculation.

## What is not included

- FCCU raw process data or labels;
- FCCU digital-twin model/source files;
- HAZOP worksheets, plant topology, tag mappings, or industrial scenario parameters;
- raw SWaT, WADI, or HAI datasets;
- dataset-specific experimental configuration files;
- internal industrial scripts or deployment assets;
- baseline implementations.

Users should obtain public benchmark datasets from their original providers and comply with the corresponding licenses and access requirements.

## Repository structure

```text
PKG_AD_reference_implementation/
├── README.md
├── CODE_AVAILABILITY.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── paper_method_defaults.json
│   └── example_workflow.json
├── docs/
│   └── METHOD_MAP.md
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── surrogate.py
│   ├── prior.py
│   ├── model.py
│   └── train_eval.py
├── scripts/
│   ├── run_demo.py
│   └── run_reference.py
└── tests/
    └── smoke_test.py
```

## Quick workflow demo

The demo uses a synthetic multivariate process generated in memory, so no external data are required.

```bash
pip install -r requirements.txt
python scripts/run_demo.py --out_dir runs/demo --quick
```

The demo performs:

```text
synthetic normal process
        ↓
80:20 chronological split + min-max scaling
        ↓
representative auxiliary abnormal responses
        ↓
RF + Fisher + temporal consistency
        ↓
process-informed prior construction
        ↓
IW + AW + EW guided normal-only learning
        ↓
validation-only threshold calibration
        ↓
point-level anomaly scoring and evaluation
```

`--quick` uses a small number of epochs only to verify the workflow. The paper-level training default remains 200 epochs with early-stopping patience 8.

## Running on user-provided data

No dataset is distributed with this repository. A user may run the reference workflow on compatible CSV files:

```bash
python scripts/run_reference.py \
  --normal_csv /path/to/normal.csv \
  --test_csv /path/to/test.csv \
  --config configs/example_workflow.json \
  --out_dir runs/example
```

Expected normal-development CSV:

```text
feature_1,feature_2,...,feature_D
...
```

Expected test CSV:

```text
feature_1,feature_2,...,feature_D,label
...
```

The `label` column is accessed only for final evaluation and is never used for prior construction, detector training, or threshold calibration.

## Important note

This repository demonstrates the **PKG-AD method and computational flow**. The included example surrogate-scenario configuration is illustrative. It should not be interpreted as the dataset-specific parameterization used to generate the numerical values reported in the manuscript.

## Code-to-paper mapping

See `docs/METHOD_MAP.md` for the correspondence between code modules and manuscript sections/equations.
