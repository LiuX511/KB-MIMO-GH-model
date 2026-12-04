import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from model import kernel_matrix, kkt_system, nonlinear


def _model_details(result):
    model = result["model"]
    x_scaled = result["x_scaled"]
    u_scaled = result["u_scaled"]
    fit_n = result["fit_n"]
    x_ago = np.cumsum(x_scaled, axis=1)
    u_ago = np.cumsum(u_scaled, axis=1)
    z_x = (x_ago[:, 1:fit_n] + x_ago[:, :fit_n - 1]).T / 2
    z_u_full = (u_ago[:, 1:] + u_ago[:, :-1]) / 2
    k = kernel_matrix(model.Z_u, model.sigma)
    l = kkt_system(model.m, fit_n - 1, z_x, k, model.gamma)
    theta = np.column_stack([np.r_[model.B[j], model.A[j], model.alpha[j]] for j in range(model.m)])
    rhs = np.vstack([np.zeros((model.m + 1, model.m)),x_scaled[:, 1:fit_n].T])
    f_zu = np.column_stack([nonlinear(z_u_full[:, t], model.Z_u, model.alpha, model.sigma)
        for t in range(z_u_full.shape[1])])
    return {"A": model.A, "B": model.B[:, None], "Lambda": model.alpha,
            "K": k, "L": l, "Theta": theta, "R": rhs,
            "Zx": z_x, "Zu": z_u_full.T, "fZu": f_zu.T,
            "X_ago": x_ago, "U_ago": u_ago,
            "KKT_max_residual": float(np.max(np.abs(l @ theta - rhs)))}


def _write_numerical_stages(result, folder, details):
    total = len(result["frame"])
    fit_n = result["fit_n"]
    dates = result["frame"]["Month"].to_numpy()
    segment = (["small_train"] * result["parameters"]["train_n"] + ["validation"] * result["parameters"]["validation_n"] + ["test"] * result["parameters"]["test_n"])
    base = pd.DataFrame({"period": np.arange(1, total + 1), "Month": dates, "segment": segment})

    def stage(values, names):
        table = base.copy()
        for j, name in enumerate(names):
            table[name] = values[j]
        return table

    x_raw, u_raw = result["x_raw"], result["u_raw"]
    x_scaled, u_scaled = result["x_scaled"], result["u_scaled"]
    x_ago, u_ago = details["X_ago"], details["U_ago"]
    z_x_full = np.full_like(x_scaled, np.nan)
    z_u_full = np.full_like(u_scaled, np.nan)
    z_x_full[:, 1:] = (x_ago[:, 1:] + x_ago[:, :-1]) / 2
    z_u_full[:, 1:] = (u_ago[:, 1:] + u_ago[:, :-1]) / 2
    f_full = np.full_like(x_scaled, np.nan)
    f_full[:, 1:] = details["fZu"].T
    prediction = np.vstack([[row["predicted"] for row in result["predictions"] if row["output"] == name] 
                            for name in result["x_names"]])
    prediction[:, 0] = x_raw[:, 0]  # The first point is the known initial condition of the time response.
    predicted_scaled = (prediction - result["x_min"]) / result["x_range"]
    raw = stage(x_raw, result["x_names"])
    for j, name in enumerate(result["u_names"]):
        raw[name + "_actual_reference"] = result["frame"][name].to_numpy(float)
        raw[name + "_used_by_model"] = u_raw[j]
        raw[name + "_source"] = ["observed"] * fit_n + ["GM11"] * (total - fit_n)
    stages = {
        "Raw and forecast drivers": raw,
        "Scaled X": stage(x_scaled, result["x_names"]),
        "Scaled U": stage(u_scaled, result["u_names"]),
        "Accumulated X": stage(x_ago, result["x_names"]),
        "Accumulated U": stage(u_ago, result["u_names"]),
        "Output background value Zx": stage(z_x_full, result["x_names"]),
        "Driver background value Zu": stage(z_u_full, result["u_names"]),
        "Nonlinear term fZu": stage(f_full, result["x_names"]),
        "Final prediction original scale": stage(prediction, result["x_names"]),
        "Final prediction scaled": stage(predicted_scaled, result["x_names"]),
    }
    with pd.ExcelWriter(folder / "table11_stages.xlsx", engine="openpyxl") as writer:
        for name, table in stages.items():
            table.to_excel(writer, sheet_name=name, index=False)


def save_scenario_result(result, folder, numerical=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    parameters = result["parameters"].copy()
    details = _model_details(result)
    parameters["KKT_max_residual"] = details["KKT_max_residual"]
    if numerical:
        parameters["purpose"] = "illustrative modeling example; not an independent test"
    (folder / "parameters.json").write_text(json.dumps(parameters, ensure_ascii=False, indent=2), encoding="utf-8")

    driver_table = pd.DataFrame(result["drivers"])
    driver_table.to_excel(folder / "drivers.xlsx", index=False)
    gm_params = driver_table[["driver", "a", "b", "train_size"]].drop_duplicates()

    points = pd.DataFrame(result["predictions"])
    with pd.ExcelWriter(folder / "predictions.xlsx", engine="openpyxl") as writer:
        for name in result["x_names"]:
            part = points[points.output == name][["date", "segment", "actual", "predicted"]]
            part = part.copy()
            part.columns = ["Time step", "Segment", "Actual", "KGHSM prediction"]
            part.to_excel(writer, sheet_name=name[:31], index=False)
    metrics = pd.DataFrame(result["metrics"])
    with pd.ExcelWriter(folder / "metrics.xlsx", engine="openpyxl") as writer:
        metrics.to_excel(writer, sheet_name="all indicators", index=False)
        for segment in ("train", "test"):
            metrics[metrics.segment == segment].to_excel(writer, sheet_name=segment, index=False)
    pd.DataFrame(result["convergence"]).to_excel(
        folder / "pso_convergence.xlsx", index=False)

    with pd.ExcelWriter(folder / "model_details.xlsx", engine="openpyxl") as writer:
        for name in ("A", "B", "Lambda", "K", "L", "Theta", "R", "Zx", "Zu", "fZu"):
            pd.DataFrame(details[name]).to_excel(writer, sheet_name=name, index=False, header=False)
        scaler_rows = []
        for kind, names, minimum, value_range in (
            ("X", result["x_names"], result["x_min"], result["x_range"]),
            ("U", result["u_names"], result["u_min"], result["u_range"])):
            for j, name in enumerate(names):
                scaler_rows.append({"type": kind, "variable": name, "minimum": float(minimum[j, 0]), "range": float(value_range[j, 0])})
        pd.DataFrame(scaler_rows).to_excel(writer, sheet_name="normalized parameter", index=False)
        gm_params.to_excel(writer, sheet_name="GM11", index=False)
    with (folder / "model.pkl").open("wb") as stream:
        pickle.dump(result["model"], stream)
    if numerical:
        _write_numerical_stages(result, folder, details)
