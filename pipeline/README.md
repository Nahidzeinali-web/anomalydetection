# Which robot joint is failing?

A pipeline that learns from healthy robot cycles only, detects faults, and names the faulty joint.
Start with **Results.ipynb**: the results are already inside, so nothing needs to be run.

## How it works

![Workflow: learn healthy movement, compare a new cycle, raise the alarm, see that the biggest error points to the wrong joint, compare each joint with physics, name the joint](results/fig_workflow.png)

In short: a robot arm is like your own arm. If someone hangs a bag on your wrist, you feel it most in your shoulder. The robot has the same problem: in this example, the weight at joint 5 shows up most at joint 2. So the method does not ask "where is the biggest error?" but "a fault at which joint would cause exactly these errors?"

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

### The thesis experiments

```
git clone https://github.com/vorausrobotik/voraus-ad-dataset published_detector
pip install "FrEIA @ git+https://github.com/VLL-HD/FrEIA@14484f1f875d5c4fedb9c4ff9d7eaa3f276bf150" pydantic
python published_detector.py 177 178 179
python experiments.py
python collision_rule.py
python changing_movement.py
python final_tables.py
python alarm_compare.py
python figures.py
python workflow.py
```

| Step | File | What it does | Time |
|---|---|---|---|
| 9 | `published_detector.py` | Trains MVT-Flow, the published detector, and asks it for the joint | 10 to 15 min per seed |
| 10 | `experiments.py` | Other methods, the method with parts changed, and weights added on paper | 10 min |
| 10b | `collision_rule.py` | The collision rule: name the last joint that reacts | 1 min |
| 11 | `changing_movement.py` | Better torque predictors for changing movements (needs the Mitsubishi data) | 15 min |
| 12 | `final_tables.py`, `alarm_compare.py` | All final numbers, saved as `results/final_*` | 1 min |
| 13 | `figures.py` | The figures | 1 min |
| 14 | `workflow.py` | The workflow picture above, drawn from one real faulty cycle | 1 s |

## Data

* voraus-AD (Brockmann et al., 2024), CC BY-NC-SA 4.0, non-commercial use
* [UR5 cross-task dataset](https://doi.org/10.5281/zenodo.24983460) (Zafar and Qin, 2026), CC BY 4.0
* [ME-AD, Mitsubishi RV-7FM](https://doi.org/10.5281/zenodo.20817531) (Giacomuzzo et al., 2026), CC BY-SA 4.0
