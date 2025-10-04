# Real-Time DRT GNN

A clean, runnable version of your notebook: a real-time, demand-responsive transport (DRT) assignment demo powered by a lightweight GNN that scores vehicle–passenger matches under simple constraints.

## What this repo shows
- Problem framing: near-real-time matching on a grid with constraints (capacity, time feasibility)
- Simple feature engineering: passenger, vehicle, and edge features
- A compact PyTorch model that learns assignment scores
- Simulation, training loop, evaluation metrics, and plots

## Project structure
```
├─ drt_gnn/
│  ├─ __init__.py
│  ├─ constants.py          # Tunable parameters
│  ├─ entities.py           # Vehicle & Passenger dataclasses
│  ├─ features.py           # Feature extraction utilities
│  ├─ models.py             # RealTimeDRT_GNN model
│  ├─ simulator.py          # Fleet + passenger sim and oracle assignment
│  ├─ system.py             # Real-time assignment pipeline
│  ├─ evaluation.py         # Metrics & evaluation loop
│  └─ visualization.py      # Plot helpers
├─ scripts/
│  └─ train_and_demo.py     # End-to-end run (train → eval → plot → demo)
├─ CS471_Final Project Code.ipynb
├─ requirements.txt
├─ .gitignore
└─ README.md
```

## Quickstart (Windows PowerShell)
1) Create a virtual environment (recommended) and install deps:
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PyTorch install fails, use the selector at https://pytorch.org/get-started/locally/ to choose the right command for your system, then re-run `pip install -r requirements.txt`.

2) Run the end-to-end script:
```
python scripts/train_and_demo.py
```
This will:
- generate synthetic training scenarios
- train the GNN
- evaluate on random tests
- show plots and print a demo assignment

## Key files
- `drt_gnn/models.py`: the GNN scoring network
- `drt_gnn/simulator.py`: synthetic environment + greedy oracle for labels
- `drt_gnn/training.py`: dataset generation and training loop
- `drt_gnn/evaluation.py`: timing and quality metrics
- `scripts/train_and_demo.py`: a clean single entrypoint

## Reproducing the notebook
The original notebook is kept at the repo root. All code was modularized into the package above. You can still open/run the notebook if you prefer an interactive flow.

## License
MIT — see `LICENSE`.