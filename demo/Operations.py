from __future__ import annotations

import time

import numpy as np
import pandas as pd

from driver import GM11
from model import KGHSM
from optimization import mypso, validation_mape


def scale_by_row(train_data, full_data):
    minimum = train_data.min(axis=1, keepdims=True)
    value_range = train_data.max(axis=1, keepdims=True) - minimum
    return (full_data - minimum) / value_range, minimum, value_range


def metric_values(actual, predicted, mase_scale):
    error = np.asarray(predicted) - np.asarray(actual)
    mae = float(np.mean(np.abs(error)))
    return {"MAE": mae, "RMSE": float(np.sqrt(np.mean(error ** 2))),
            "MAPE": float(np.mean(np.abs(error) / np.abs(actual)) * 100.0),
            "MASE": float(mae / mase_scale)}


def forecast_drivers(frame, u_names, fit_n, test_n, case_id, scenario_id):
    prepared = frame.copy()
    rows = []
    for name in u_names:
        actual = frame[name].to_numpy(float)
        model = GM11().fit(actual[:fit_n])
        prepared.loc[fit_n:, name] = model.predict(test_n)
        for index, date in enumerate(frame["Month"]):
            segment = "train" if index < fit_n else "test"
            rows.append({"case_id": case_id, "scenario_id": scenario_id,
                         "date": date, "segment": segment, "driver": name,
                         "actual_u": float(actual[index]),
                         "used_u": float(prepared.loc[index, name]),
                         "source": "actual" if index < fit_n else "GM11_forecast",
                         **model.get_params()})
    return prepared, rows


def choose_parameters(config, case, scenario, x_scaled, u_scaled, x_min, x_range):
    train_n, valid_n, _ = case["split"]
    kwargs = {"x_total": x_scaled, "u_total": u_scaled, "num_train": train_n, "num_valid": valid_n, "x_min": x_min, "x_range": x_range}
    settings = {**config["pso"], **case.get("pso", {})}
    candidates = []
    histories = []
    restart_rows = []
    base_seed = case.get("seed", case.get("seed_base", 0) + scenario["m"] * 100) # Set a random seed to ensure reproducibility
    for restart in range(settings["restarts"]):
        seed = base_seed + restart * 1000 # Set a random seed to ensure reproducibility
        score, selected, curve, positions = mypso(
            validation_mape, 2, np.asarray(settings["lb"]),
            np.asarray(settings["ub"]), population=settings["population"],
            max_iter=settings["iterations"], omega=settings["omega"],
            c1=settings["c1"], c2=settings["c2"], seed=seed, **kwargs)
        candidates.append((float(score), np.asarray(selected)))
        restart_rows.append({"restart": restart + 1, "seed": seed, "validation_MAPE": float(score), "gamma": float(selected[0]), "sigma": float(selected[1])})
        for iteration, (fitness, position) in enumerate(zip(curve, positions)):
            histories.append({"case_id": case["id"], "scenario_id": scenario["id"],
                              "restart": restart + 1, "seed": seed,
                              "iteration": iteration, "validation_MAPE": float(fitness),
                              "gamma": float(position[0]), "sigma": float(position[1])})
    score, selected = min(candidates, key=lambda item: item[0])
    return selected, score, histories, restart_rows, settings, base_seed


def run_scenario(config, case, scenario, frame):
    start_time = time.perf_counter()
    train_n, valid_n, test_n = case["split"]
    fit_n = train_n + valid_n
    x_names = case["variables"][:scenario["m"]]
    u_names = case["variables"][scenario["m"]:]
    prepared, drivers = forecast_drivers(frame, u_names, fit_n, test_n,
                                         case["id"], scenario["id"])
    x_raw = frame[x_names].to_numpy(float).T
    u_raw = prepared[u_names].to_numpy(float).T

    x_scaled, x_min, x_range = scale_by_row(x_raw[:, :train_n], x_raw)
    u_scaled, _, _ = scale_by_row(u_raw[:, :train_n], u_raw)
    selected, validation_score, histories, restart_rows, settings, seed = choose_parameters(
        config, case, scenario, x_scaled, u_scaled, x_min, x_range)

    # Parameter Selection Stage
    selection_model = KGHSM(*selected).fit(x_scaled[:, :train_n], u_scaled[:, :train_n])
    selection_x1 = np.cumsum(x_scaled[:, :train_n], axis=1)
    selection_u1 = np.cumsum(u_scaled[:, :train_n], axis=1)
    selection_train = np.zeros((len(x_names), train_n))
    selection_train[:, 0] = x_scaled[:, 0]
    for t in range(1, train_n):
        selection_train[:, t] = selection_model.predict(selection_x1[:, t - 1], selection_u1[:, t - 1], u_scaled[:, t:t + 1])[:, 0]
    validation_scaled = selection_model.predict(selection_model.x1_train_last, selection_model.u1_train_last, u_scaled[:, train_n:fit_n])
    selection_prediction = np.hstack([selection_train, validation_scaled]) * x_range + x_min

    x_final_scaled, x_final_min, x_final_range = scale_by_row(x_raw[:, :fit_n], x_raw)
    u_final_scaled, u_final_min, u_final_range = scale_by_row(u_raw[:, :fit_n], u_raw)
    model = KGHSM(*selected).fit(x_final_scaled[:, :fit_n], u_final_scaled[:, :fit_n])
    final_train_scaled = np.hstack([np.full((len(x_names), 1), np.nan), model.predict(x_final_scaled[:, 0], u_final_scaled[:, 0], u_final_scaled[:, 1:fit_n])])
    test_scaled = model.predict(model.x1_train_last, model.u1_train_last, u_final_scaled[:, fit_n:])
    predictions = np.hstack([final_train_scaled, test_scaled]) * x_final_range + x_final_min

    point_rows, metric_rows = [], []
    segments = ["train"] * fit_n + ["test"] * test_n
    for j, output in enumerate(x_names):
        mase_scale = np.mean(np.abs(np.diff(x_raw[j, :fit_n])))
        for index, date in enumerate(frame["Month"]):
            point_rows.append({"case_id": case["id"], "scenario_id": scenario["id"],
                               "segment": segments[index], "output": output,
                               "date": date, "actual": float(x_raw[j, index]),
                               "predicted": float(predictions[j, index])})
        for segment, values in (("train", slice(1, fit_n)), ("test", slice(fit_n, fit_n + test_n))):
            metric_rows.append({"case_id": case["id"], "scenario_id": scenario["id"], "segment": segment, "output": output,"n": len(range(*values.indices(len(frame)))),
                                **metric_values(x_raw[j, values], predictions[j, values], mase_scale)})
    for segment, values in (("train", slice(1, fit_n)), ("test", slice(fit_n, fit_n + test_n))):
        partial = [row for row in metric_rows if row["segment"] == segment]
        metric_rows.append({"case_id": case["id"], "scenario_id": scenario["id"], "segment": segment, "output": "__overall__",
                            "n": len(range(*values.indices(len(frame)))), **{key: float(np.mean([row[key] for row in partial]))
                               for key in ("MAE", "RMSE", "MAPE", "MASE")}})
    selection_metrics = []
    for j, output in enumerate(x_names):
        scale = np.mean(np.abs(np.diff(x_raw[j, :train_n])))
        for segment, values in (("inner_train", slice(0, train_n)),("validation", slice(train_n, fit_n))):
            selection_metrics.append({"segment": segment, "output": output,
                                      "n": values.stop - values.start, **metric_values(x_raw[j, values], selection_prediction[j, values], scale)})
    for segment in ("inner_train", "validation"):
        partial = [row for row in selection_metrics if row["segment"] == segment]
        selection_metrics.append({"segment": segment, "output": "__overall__",
                                  "n": partial[0]["n"], **{key: float(np.mean([row[key] for row in partial])) for key in ("MAE", "RMSE", "MAPE", "MASE")}})

    parameter_row = {"case_id": case["id"], "scenario_id": scenario["id"],
                     "gamma": float(selected[0]),
                     "sigma": float(selected[1]),
                     "validation_MAPE": float(validation_score),
                     "seed": seed, "train_n": train_n,
                     "validation_n": valid_n, "test_n": test_n,
                     "lb": settings["lb"], "ub": settings["ub"],
                     "population": settings["population"],
                     "iterations": settings["iterations"],
                     "omega": settings["omega"], "c1": settings["c1"],
                     "c2": settings["c2"], "restarts": settings["restarts"],
                     "runtime_seconds": time.perf_counter() - start_time,
                     "driver_method": "GM(1,1)",
                     "validation_U": "actual",
                     "test_U": "GM11_forecast",
                     "train_metric_protocol": "final refit; full-segment simulation; initial point excluded",
                     "test_metric_protocol": "final refit; fixed-origin full-horizon forecast"}
    return {"predictions": point_rows, "metrics": metric_rows, "drivers": drivers,
            "parameters": parameter_row, "convergence": histories,
            "restarts": restart_rows, "selection_metrics": selection_metrics,
            "selection_prediction": selection_prediction, "model": model,
            "frame": frame, "prepared": prepared, "x_names": x_names,
            "u_names": u_names, "x_raw": x_raw, "u_raw": u_raw,
            "x_scaled": x_final_scaled, "u_scaled": u_final_scaled,
            "x_min": x_final_min, "x_range": x_final_range,
            "u_min": u_final_min, "u_range": u_final_range, "fit_n": fit_n}
