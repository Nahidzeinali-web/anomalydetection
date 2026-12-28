# Robot anomaly detection: which joint is failing?

A robot arm picks up a can, moves it and puts it down, over and over. Sometimes something goes wrong.
This project learns from **healthy cycles only**, then detects faults and names the joint that has the problem.

## Start here

| Open | What you will see |
|---|---|
| [Results](pipeline/Results.ipynb) | What works, what does not, and how sure we are |
| [A simple tour of the data](robot_dataset_simple_tour.ipynb) | The dataset in plain language, no background needed |
| [The pipeline](pipeline/README.md) | How each step works and how to run it |

Charts are already saved inside the notebooks.

## First results: naming the right joint

| Fault | Blame the biggest error | Physics-based method |
|---|---|---|
| Added weight | 5% | **77%** |
| Friction | 86% | 87% |
| Motor commutation | **100%** | 88% |
| All three | 58% | **83%** |

Guessing gives about 17%. These are early results from one robot and one task, on faulty cycles held back until the method was fixed.
Those cycles share fault settings with the ones used during development. About 17% of healthy test cycles still raise a false alarm.
See the notebook for confidence intervals and limits.

## Run it yourself

1. Download the [100 Hz dataset](https://media.vorausrobotik.com/voraus-ad-dataset-100hz.parquet) (about 1.1 GB, too large to store here) into this folder. Keep its name.
2. Run:

```
cd pipeline
pip install -r requirements.txt
python run_pipeline.py
```

`preliminary_test.py` is the short first experiment that came before the pipeline.

## Data source

Brockmann, Rudolph, Rosenhahn and Wandt, [*The voraus-AD Dataset for Anomaly Detection in Robot Applications*](https://arxiv.org/abs/2311.04765), 2024.
See the [official project](https://github.com/vorausrobotik/voraus-ad-dataset).
The dataset is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial use).
