# KGHSM: Kernel-Based MIMO Grey Hammerstein System Model

This repository shares **my own exploratory modeling idea** and a demonstration implementation of **KGHSM(1, m, n)**, a kernel-based multi-input multi-output grey Hammerstein system model for small-sample multivariate forecasting. The formulation and code reflect my current understanding and may contain errors or limitations. I am sharing them for discussion and experimentation, and welcome questions, critical feedback, and corrections.

The repository includes the mathematical formulation, two energy-market cases with three output configurations each, and an illustrative numerical example.

- [Model formulation and derivation](model.md): model definition, time response, primal and dual estimation, identifiability, kernel representation, driver forecasting, and hyperparameter optimization.
- [Python demo](demo/): model implementation, input workbooks, configuration, and result export.

## Model overview

KGHSM combines first-order accumulated sequences, coupled linear dynamics, and a nonlinear external driving term:

$$
\frac{d\mathbf{X}^{(1)}(t)}{dt}
=\mathbf{A}\mathbf{X}^{(1)}(t)
+\boldsymbol{f}\bigl(\mathbf{U}^{(1)}(t)\bigr)
+\mathbf{B}.
$$

Here, **m** is the number of output sequences and **n − 1** is the number of external driving sequences. An RBF kernel represents the nonlinear driving function. Model coefficients are estimated by solving KKT linear systems, and particle swarm optimization (PSO) selects the regularization parameter `gamma` and kernel width `sigma`.

The modeling procedure is:

1. Normalize the sequences and calculate their first-order accumulations and background values.
2. Construct the RBF Gram matrix and the KKT systems; estimate the coupling matrix, constant vector, and kernel coefficients.
3. Select `gamma` and `sigma` using validation MAPE.
4. Refit using the combined training and validation data, then forecast test-period drivers with GM(1,1).
5. Evaluate the time response, restore the original sequences by differencing, and reverse normalization.

The validation-driver convention used by the current demo is described under [Data use and implementation scope](#data-use-and-implementation-scope).

## Repository structure

```text
.
├── README.md
├── Kernel-Based MIMO Grey Hammerstein System Model.md                    # Mathematical formulation and derivation
└── demo/
    ├── run_all.py              # Entry point for all seven runs
    ├── Operations.py           # Scaling, scenario execution, and evaluation
    ├── model.py                # RBF kernel, KKT estimation, and time response
    ├── driver.py               # GM(1,1) driver forecasting
    ├── optimization.py         # Validation objective and PSO
    ├── save_results.py         # Excel, JSON, and model export
    ├── e1_config.json          # Data assignments, splits, seeds, and PSO settings
    └── input_data/
        ├── power.xlsx
        ├── oil.xlsx
        └── numerical_example.xlsx
```

## Quick start

The demo uses Python with `numpy`, `scipy`, `pandas`, and `openpyxl`. From the repository root, install the dependencies and run:

```bash
python -m pip install numpy scipy pandas openpyxl
python demo/run_all.py
```

The script locates its configuration and data relative to `demo/run_all.py`. It runs the six application scenarios followed by the numerical example. Each run repeats PSO with the configured seeds, so the complete demo involves multiple optimization runs.

Results are created in **`demo/result/`**. If that directory already exists, the entry script raises `FileExistsError` before running any scenarios. To rerun, rename or move the previous result directory, or change `RESULT_DIR` in `demo/run_all.py`.
