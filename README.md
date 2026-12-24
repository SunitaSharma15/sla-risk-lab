# Service desk | Predicting SLA breaches at ticket creation

**Sunita Sharma** · Python · pandas · scikit-learn · Applied machine learning

A support lead has limited time to review new tickets. Which ones are likely to exceed their service-level agreement (SLA) deadline? This reproducible experiment ranks tickets for human review using information available at intake.

**Result on 600 synthetic future tickets** — Logistic regression flagged 104 tickets. Of those, 67 breached their deadline and 37 were false alarms. It missed 29 of the 96 breaches. A review queue of that size would need a staffing check before any pilot.

![Validation average precision across four models](results/comparison.png)

## How I chose the model

1. Sort 3,000 simulated tickets by creation time. Train on the earliest 1,800, validate on the next 600 and reserve the latest 600 for final evaluation.
2. Fit median imputation, standardisation and category encoding on training rows inside each pipeline. Ignore unseen categories during transformation.
3. Compare a constant baseline, logistic regression, a random forest and a neural network with 32, 16 and 8 hidden units across three layers. Rank by validation average precision (AP), which summarises precision across recall levels. A constant score gives AP equal to the breach rate.
4. Select logistic regression (AP 0.732 versus 0.704 for the network). Choose a score cutoff by maximising validation F1 over 0.05 to 0.95 in steps of 0.05. Freeze the fitted model and cutoff before evaluating the holdout.

| Holdout cutoff | AP | Precision | Recall | F1 | Correct non-alerts |
|---:|---:|---:|---:|---:|---:|
| 0.35 | 0.733 | 64.4% | 69.8% | 0.670 | 467 |

[Validation results](results/validation.csv) · [Holdout confusion counts](results/holdout.csv) · [Exploratory cluster profiles](results/segments.csv)

A separate K-means exercise groups training tickets by intake features. With three clusters, one group contains weekend tickets. Cluster IDs have no severity ordering and are excluded from classification.

## Reproduce locally

Extract the ZIP and open the folder containing `sla.py` in VS Code. Use Python 3.12 and the Python and Jupyter extensions. In Windows PowerShell run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt ipykernel
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe sla.py
```

On macOS or Linux use `python3.12` and `.venv/bin/python` respectively. The last command regenerates the synthetic CSV and results, overwriting the example files. Seed 42 is fixed. Numerical results can vary slightly across machines. For the workshop, defer that last command until Day 5.

## Explore the code

Select the .venv kernel in each notebook. Each starts independently. Run from the top and complete the final exercise.

| Lab | Question |
|---|---|
| [01 · Python, NumPy and pandas](notebooks/01-lab.ipynb) | Which ticket categories have the highest historical breach rates? |
| [02 · Visualisation and preprocessing](notebooks/02-lab.ipynb) | How do we handle an unknown queue length? |
| [03 · Classification and clustering](notebooks/03-lab.ipynb) | How do predictions differ from groups found without labels? |
| [04 · Deep learning](notebooks/04-lab.ipynb) | Does a deeper network improve ranking? |
| [05 · Model evaluation](notebooks/05-lab.ipynb) | How many alerts can the team handle? |

## Data and limitations

[Generator and training code](sla.py) · [Dataset](data/tickets.csv) · [Tests](tests/test_sla.py)

Each row represents a ticket created at a simulated two-hour interval. Inputs are category, queue length (occasionally missing), available agents, weekend flag and deadline in hours. The creation timestamp controls ordering. The target is 1 when simulated resolution time strictly exceeds the deadline. Resolution time is unavailable at intake and excluded from features.

This educational benchmark reflects assumptions in the generator. It cannot establish business savings or generalisation to a real service desk. A pilot would need mature labels at each training cutoff, real staffing constraints, validation across multiple time windows and monitoring of alert volume, missed breaches and performance by category. No automated ticket decisions are made.
