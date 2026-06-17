# Bidirectional IoT Gateway

Hybrid rule-based and machine-learning intrusion detection for IoT gateways, combining real-time traffic feature extraction, threshold-based rules, a large-payload guard, and a Random Forest classifier into a single bidirectional (inbound/outbound) enforcement pipeline using nftables.

## Repository Structure

```
bidirectional-iot-gateway/
├── data/
│   ├── live/         # Original collected dataset (inbound/outbound, normal/attack)
│   └── public/        # Scripts to download public reference datasets (N-BaIoT, CICIoT2023)
├── src/
│   ├── features/       # Real-time feature extraction
│   ├── detection/       # Rule engine, guard, and combined decision pipeline
│   ├── models/         # Model training (Random Forest)
│   └── enforcement/      # nftables / bridge setup for live enforcement
├── attack_generation/    # Traffic and attack generation scripts (hping3, scapy)
├── experiments/        # Experiment scripts reproducing paper tables
├── figures/          # Figure generation scripts
├── results/          # Raw experiment outputs (csv/log)
└── models/           # Trained model artifacts
```

## Status

All core components are implemented and tested against the live dataset: feature extraction, rule engine, large-payload guard, combined decision pipeline, live Random Forest training, enforcement scripts, attack/traffic generation, and figure generation. Public-dataset experiment scripts (CICIoT2023, N-BaIoT-style) reflect the original exploratory runs; see `experiments/README.md` for details.

## Installation

```bash
git clone https://github.com/<your-username>/bidirectional-iot-gateway.git
cd bidirectional-iot-gateway
pip install -r requirements.txt
```

## Data

See [`data/live/DATA_DICTIONARY.md`](data/live/DATA_DICTIONARY.md) for feature descriptions of the collected dataset.
Currently `data/live/inbound.csv` contains 19,000 windows (13,000 normal / 6,000 attack) and `data/live/outbound.csv` contains 14,000 windows (6,000 normal / 8,000 attack); see the data dictionary for label semantics and known caveats. Profile-based train/test splits are provided under `data/live/splits/` (regenerate with `data/live/splits/generate_splits.py`).
Public reference datasets (N-BaIoT, CICIoT2023) can be fetched via `data/public/download_datasets.sh`.

See [`experiments/README.md`](experiments/README.md) for a map between the numbered experiment scripts and the paper's stages/tables.

## Citation

If you use this code or dataset, please cite as described in [`CITATION.cff`](CITATION.cff).

## License

- Code: [MIT License](LICENSE)
- Dataset: [CC BY 4.0](DATA_LICENSE)
