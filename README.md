# Network Intrusion Detection

Machine learning project that detects malicious network traffic using the **CIC-IDS-2017** dataset. It classifies network flows as normal or attack, using XGBoost with a tuned decision threshold.

## Project structure

```
projet/
├── donnees.py              # Loads and prepares the dataset
├── analyse.py              # Main analysis and model training
├── ajuster_seuil.py        # Tunes the decision threshold of the model
├── requirements.txt        # Python libraries needed
├── Installer_et_lancer.cmd # Windows script: installs everything and runs the project
└── resultats/              # Saved results and trained model (.joblib)
```

## Dataset

This project uses [CIC-IDS-2017](https://www.unb.ca/cic/datasets/ids-2017.html) (Canadian Institute for Cybersecurity).

The dataset is **not included** in this repository because the files are too large for GitHub. To run the project:

1. Download the CSV files (`MachineLearningCSV`) from the link above.
2. Place them in a folder named `CIC-IDS-2017/CSVs/` at the root of the project.

## Installation

You need Python 3.10 or newer.

```
git clone https://github.com/zouhairslaiki/Network-intrusion-detection.git
cd Network-intrusion-detection/projet
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Windows, you can also double-click `Installer_et_lancer.cmd` to do this automatically.

## Usage

```
python analyse.py
python ajuster_seuil.py
```

## Technologies

Python, pandas, scikit-learn, XGBoost, matplotlib, seaborn, joblib

## Author

Zouhair Slaiki, Computer Engineering student at EMSI Tanger
