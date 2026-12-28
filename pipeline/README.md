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
| 8 | `other_robots.py` | Repeats the test on a UR5 and a Mitsubishi arm. Run it separately (see below) |

### The test on other robots

```
python get_other_robots.py
python other_robots.py
```

The first command downloads about 1.3 GB and can take an hour or more. The second takes about 20 minutes. To score again from zero, delete `results/other_*.csv` and `cache/other_*.npy`.

## Data

* voraus-AD (Brockmann et al., 2024), CC BY-NC-SA 4.0, non-commercial use
* [UR5 cross-task dataset](https://doi.org/10.5281/zenodo.24983460) (Zafar and Qin, 2026), CC BY 4.0
* [ME-AD, Mitsubishi RV-7FM](https://doi.org/10.5281/zenodo.20817531) (Giacomuzzo et al., 2026), CC BY-SA 4.0
