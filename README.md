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

## How it works

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "rankSpacing": 30}}}%%
flowchart TD
    A["<b>1. Record the robot</b><br/>It repeats the same job: 2,122 cycles"] --> B["<b>2. Learn what is normal</b><br/>A network studies 948 healthy cycles and<br/>learns the torque each joint should need"]
    B --> C["<b>3. Check a new cycle</b><br/>Error = measured torque minus predicted torque"]
    C --> D{"<b>4. Is the error<br/>unusually big?</b>"}
    D -- No --> E["Robot looks healthy"]
    D -- Yes --> F["<b>5. Ask physics</b><br/>A fault at which joint would<br/>cause exactly these errors?"]
    F --> G["<b>6. Name the joint</b><br/>For example: check joint 5"]
    G --> H["<b>7. Compare with the true joint</b><br/>Correct in 84% of 389 faulty cycles<br/>(blaming the biggest error: 57%)"]
    H --> I["<b>8. Try two other robots</b><br/>Works when the movement is fixed,<br/>unreliable when it changes"]
```

**Why step 5 is needed:** if someone hangs a bag on your wrist, you feel it most in your shoulder. A robot is the same: a weight at joint 5 can show up most at joint 2. So the biggest error often points to the wrong joint.

In the 84% test, step 5 is scored on all 389 cycles, whether or not the alarm in step 4 went off.

## Results: naming the right joint

| Fault | Blame the biggest error | Physics-based method |
|---|---|---|
| Added weight | 6% | **74%** |
| Friction | 84% | 88% |
| Motor commutation | **100%** | 98% |
| All three | 57% | **84%** |

Guessing gives about 17%. The scores cover all 389 faulty cycles with a known joint. Each fault group is scored by the version of the method that did best on the *other* groups.

**Known limit:** weight on joint 1 cannot be told apart from weight on joint 2, because sensor drift hides the tiny difference. On joints 3 to 6, added weight is located correctly 95% of the time.

The method was designed on this dataset. See the notebook for confidence intervals and limits.

### Against other methods

All learned from the same 948 healthy cycles, except where a limit was tuned on other faults. MVT-Flow is the published detector, trained here with its authors' code.

| Method | Correct joint |
|---|---|
| **Physics-based method** | **84%** |
| PCA | 61% |
| Network, biggest error | 57% |
| Controller's own torque model | 53% |
| Distance to the average healthy cycle | 46% |
| MVT-Flow, asked for a joint | 45% |
| Collision rule: last joint that reacts | 38% (56% with a tuned limit) |
| *Reference: collision rule that is told which faults are weights* | *75%* |

The last row matters. The added weights appear to sit just before their joint, so a simple rule that knows this does much better. Our method is not told the kind of fault and is still 9 points ahead (95% interval 2 to 18). We added that row after seeing the plain rule fail.

MVT-Flow is the better *detector* (93.8% AUROC against 92.1%). Using it as the alarm and our method for the joint looks promising: 8% false alarms, and the right joint after 93% of the alarms on faults with a known joint. We tried that after seeing the other results, so it needs a fresh test.

## Does it work on other robots?

| Test | Blame the biggest error | Physics-based method |
|---|---|---|
| UR5, weight at the gripper | 0% | **98%** |
| UR5, friction at joint 3 | 98% | **100%** |
| Mitsubishi, wear at joint 3, fixed movement | 83% | **92%** |
| Mitsubishi, wear at joint 3, changing movement | **27%** | 14% |

It transfers when the robot repeats a fixed movement, and **fails when the movement changes** from cycle to cycle. A better torque predictor repaired one of the two changing-movement tasks (16% to 83%) but not the other (12% to 3%). There are few independent fault cases here, and the UR5 weight result came after we corrected that robot's motor constants, so it still needs confirmation.

**Warning for users of the UR5 dataset:** in three of its four tasks, the faulty recordings use a different arm posture than the healthy ones. We leave those tasks out, because any method would call them "unusual".

## Main weakness: false alarms

The robot's sensors drift slowly, and an alarm can mistake that for a fault. Our alarm ignores moderate drift, but the problem is not solved:

- **18%** of the healthy cycles recorded between the faults still raise a false alarm.
- **72%** of the faults are caught (average over 12 types).

Detection reaches 92% AUROC on the standard test, but only about 83% against those harder healthy cycles.

## Run it yourself

1. Download the [100 Hz dataset](https://media.vorausrobotik.com/voraus-ad-dataset-100hz.parquet) (about 1.1 GB, too large to store here) into this folder. Keep its name.
2. Run:

```
cd pipeline
pip install -r requirements.txt
python run_pipeline.py
```

## Data source

Brockmann, Rudolph, Rosenhahn and Wandt, [*The voraus-AD Dataset for Anomaly Detection in Robot Applications*](https://arxiv.org/abs/2311.04765), 2024.
See the [official project](https://github.com/vorausrobotik/voraus-ad-dataset).
The dataset is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial use).

The other robots: [UR5 cross-task dataset](https://doi.org/10.5281/zenodo.24983460) (Zafar and Qin, 2026, CC BY 4.0) and [ME-AD](https://doi.org/10.5281/zenodo.20817531) (Giacomuzzo et al., 2026, CC BY-SA 4.0). See the [pipeline README](pipeline/README.md) to run that test.
