import json
import time
from pathlib import Path

import pandas as pd

from Operations import run_scenario
from save_results import save_scenario_result


HERE = Path(__file__).resolve().parent
RESULT_DIR = HERE / "result"
RESULT_DIR.mkdir()

config = json.loads((HERE / "e1_config.json").read_text(encoding="utf-8"))


for case_id in ("power", "oil"):
    case = {**config["cases"][case_id], "id": case_id}
    frame = pd.read_excel(HERE / case["file"], sheet_name="Monthly Data")
    frame["Month"] = pd.to_datetime(frame["Month"])
    frame = frame.sort_values("Month").reset_index(drop=True)
    for scenario in config["scenarios"]:
        print(f"start running {case_id}/{scenario['id']} ...", flush=True)
        start = time.perf_counter()
        result = run_scenario(config, case, scenario, frame)
        folder = RESULT_DIR / case_id / scenario["id"]
        save_scenario_result(result, folder)
        print(f"achieve {case_id}/{scenario['id']}: "
              f"gamma={result['parameters']['gamma']:.6f}, "
              f"sigma={result['parameters']['sigma']:.6f}, "
              f"test MAPE={result['metrics'][-1]['MAPE']:.6f}%, ")


case_id = "numerical_example"
case = {**config["cases"][case_id], "id": case_id}
frame = pd.read_excel(HERE / case["file"], sheet_name="Monthly Data")
frame["Month"] = pd.to_datetime(frame["Month"])
frame = frame.sort_values("Month").reset_index(drop=True)
scenario = {"id": "S1_m2_n5", "m": 2}
print("Start running the numerical example ...", flush=True)
start = time.perf_counter()
result = run_scenario(config, case, scenario, frame)
save_scenario_result(result, RESULT_DIR / case_id, numerical=True)
print(f"achieve: gamma={result['parameters']['gamma']:.6f}, "
      f"sigma={result['parameters']['sigma']:.6f}, ")
