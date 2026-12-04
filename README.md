# KGHSM Code for Six Application Scenarios and the Numerical Example

This folder contains the KGHSM source code, input data, configuration, and instructions for reproducing the results. The `e1_config.json` file defines the variable order, chronological data splits, and PSO settings. The model formulation is the same as that used in E1. Repeated matrix-exponential calculations in the time-response function are reused to reduce unnecessary computation.

## Files

| File | Purpose |
|---|---|
| `run_all.py` | Direct entry script that sequentially runs the six application scenarios and the numerical example. |
| `Operations.py` | Functions for normalization, driver forecasting, hyperparameter selection, and single-scenario execution. |
| `driver.py` | Forecasts the driving variables over the test period using GM(1,1). |
| `model.py` | Implements KGHSM using the formulation and calculation steps adopted in E1. |
| `optimization.py` | Implements the validation objective and PSO. |
| `save_results.py` | Saves metrics, predictions, driving variables, and complete model parameters for each scenario. |
| `e1_config.json` | Input configuration containing data paths, variable assignments, chronological splits, and PSO settings. |
| `input_data/power.xlsx`, `input_data/oil.xlsx` | Input data for the two application cases. |
| `input_data/numerical_example.xlsx` | Input data for the 30-period numerical example. |

The code requires Python with `numpy`, `scipy`, `pandas`, and `openpyxl`.

## Running the Code

Run the following command in this folder:

```bash
python run_all.py
```

For every scenario, PSO is rerun on the validation set to select the hyperparameters. Results are written to a newly created `result/` folder. If `result/` already exists, the program stops before execution to avoid overwriting previous results. To rerun the experiments, first back up and rename the existing `result/` folder, or change `RESULT_DIR` near the top of `run_all.py`.

The six application scenarios are saved under folders such as `result/power/S1_m2_n5/`. The numerical example is saved separately under `result/numerical_example/`. Each scenario contains:

- `drivers.xlsx`: GM(1,1) forecasts of the test-period driving variables and the corresponding GM parameters;
- `predictions.xlsx` and `metrics.xlsx`: large-training-set and test-set results from the final model;
- `pso_convergence.xlsx`: the best validation objective recorded at every PSO iteration;
- `parameters.json`, `model_details.xlsx`, and `model.pkl`: the selected gamma and sigma, PSO configuration, runtime, matrices A, B, Lambda, K, and L, normalization parameters, and the final fitted model.

The numerical example additionally saves `table11_stages.xlsx`, which contains the raw data, forecast driving variables, normalized data, accumulated data, background values, nonlinear terms, and final predictions. **The numerical example is provided solely to demonstrate the modeling procedure. Its test-period reference values are not independent experimental observations and must not be used as evidence of out-of-sample forecasting accuracy.**

The program selects hyperparameters on the validation set but does not save the detailed PSO restart records, pointwise validation-stage predictions and metrics, or another copy of the complete driver-augmented dataset.

## Chronological Data Use

For the power case, the small training, validation, and test sets contain 17, 8, and 7 observations, respectively. For the oil case, they contain 19, 7, and 7 observations. The numerical example uses a 14/10/6 split. The model is first fitted on the small training set, and the observed driving variables in the validation period are used to select gamma and sigma. After hyperparameter selection, the model is refitted on the combined small-training and validation data. GM(1,1) forecasts only the test-period driving variables, and the final model uses those forecast drivers to generate the test-period outputs. The upper bound of gamma is 500 for the numerical example and 300 for the two application cases.
