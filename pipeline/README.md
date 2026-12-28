# Which robot joint is failing?

A pipeline that learns from healthy robot cycles only, detects faults, and names the faulty joint.
Start with **Results.ipynb**: the results are already inside, so nothing needs to be run.

## Run it again

```
pip install -r requirements.txt
python run_pipeline.py
```

The dataset file `voraus-ad-dataset-100hz.parquet` must be in the folder above this one.
It takes about 5 minutes on a recent Mac. Finished steps are skipped; to redo everything, delete `results/` and `cache/`.

| Step | File | What it does |
|---|---|---|
| 1 | `data.py` | Loads the signals and checks the official split (948 training, 1,174 test cycles) |
| 2 | `arm.py` | Recovers the arm's dimensions from healthy cycles |
| 3 | `model.py` | Trains networks that predict each joint's torque from the commanded motion |
| 4 | `localize.py` | Matches the prediction errors to the physics of each possible fault |
| 5 | `drift.py` | Raises the alarm while ignoring slow sensor drift |
| 6 | `evaluate.py` | Scores detection and joint accuracy for each run, for every version of the method that was compared |
| 7 | `summary.py` | Combines the runs, with 95% confidence intervals. Each fault group is scored by the version chosen on the other groups |

Data: voraus-AD (Brockmann et al., 2024), CC BY-NC-SA 4.0, non-commercial use.
