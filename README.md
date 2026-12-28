# Robot anomaly detection: a simple tour of the data

A robot arm picks up a can, moves it and puts it down, over and over. Sometimes something goes wrong.
Can we tell just by looking at the sensor readings?

[**Open the notebook**](robot_dataset_simple_tour.ipynb) to explore the voraus-AD dataset in plain language.
No robotics or data science background is needed, and the charts are already saved inside.

## Run it yourself

1. Download the [100 Hz dataset](https://media.vorausrobotik.com/voraus-ad-dataset-100hz.parquet) (about 1.1 GB). It is too large to store here.
2. Put the file in the same folder as the notebook, and keep its name: `voraus-ad-dataset-100hz.parquet`.
3. Open the notebook in Jupyter or VS Code and run the cells from the top. The first cell installs the packages it needs.

## Data source

Brockmann, Rudolph, Rosenhahn and Wandt, [*The voraus-AD Dataset for Anomaly Detection in Robot Applications*](https://arxiv.org/pdf/2311.04765.pdf), 2023.
See the [official project](https://github.com/vorausrobotik/voraus-ad-dataset).
The dataset is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial use).
