# Bidirectional Edge-Based IoT Security Gateway

**Simultaneous Inbound DDoS Protection and Outbound Botnet Detection on Raspberry Pi 4**

[![tests](https://github.com/mustafagasimzada/Bidirectional-IoT-Gateway/actions/workflows/tests.yml/badge.svg)](https://github.com/mustafagasimzada/Bidirectional-IoT-Gateway/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![Code license](https://img.shields.io/badge/code-MIT-green)
![Data license](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey)

**Mustafa Gasimzada, Mulkum Badalov**
Wireless Systems, Networks & Cybersecurity (WINS) Lab, Middle East Technical University (METU), Ankara, Turkey

Published at **ICIT 2026**: the 14th International Conference on Information Technology, IoT and Smart City, Shanghai Jiao Tong University, Shanghai, China, 11–13 December 2026. The proceedings will be published by ACM.
🏆 This work received the **Best Presentation Award** at ICIT 2026.

---

## Overview

Existing IoT defences either protect a device from **inbound** attacks or detect a device that is already compromised and sending **outbound** attack traffic. They rarely do both on one small edge node. This gateway does both.

It is a Raspberry Pi 4 running as a **transparent Layer 2/3 bridge** in front of an IoT device. The Pi inspects traffic in both directions in real time. It blocks attackers in the Linux kernel with **O(1) nftables sets**, and it quarantines the protected device if that device starts behaving like a bot. The protected device needs no changes.

<p align="center"><img src="figures/architecture.png" width="720" alt="Bidirectional transparent bridge architecture"></p>

Each 1-second window of traffic is reduced to **seven flow features** (Eq. 1). The window is then judged by a guarded union of three components (Eq. 4):

```
D(x) = ( RF(x)  OR  R(x) )  AND NOT  G(x)
         |          |                 |
         |          |                 +-- large-payload guard (Eq. 3): vetoes false positives on legitimate video
         |          +-- deterministic rules (Eq. 2): rand-source floods, small+fast floods, SYN floods
         +-- per-direction Random Forest (100 trees, depth 10)
```

The paper reports the following results:

| Stage | Data | Result |
|---|---|---|
| 1 | N-BaIoT, 9 devices | 99.996% accuracy (Decision Tree, 5 features, stratified 5-fold CV) |
| 2 | CICIoT2023, 105 devices | Random Forest F1 = 0.9920 with a leakage-resistant file-based split |
| 3 | Bidirectional live testbed on a physical Raspberry Pi 4 | 100% TPR on every inbound flood, 94–100% TPR on outbound botnet traffic, 0–0.5% FPR, detector under 9% average CPU, blocking latency under 1 ms |

The outbound results come from a **controlled feasibility study** with self-generated attack traffic (hping3/Scapy), not real malware. The paper discusses this limitation in Sections 8.1 and 10.

## Repository structure

```
bidirectional-iot-gateway/
├── src/
│   ├── gateway.py            # End-to-end gateway: capture -> features -> decision -> nftables (Algorithm 1)
│   ├── features/extractor.py # 7-feature, 1-second window extraction (Eq. 1)
│   ├── detection/            # rule_engine.py (Eq. 2), guard.py (Eq. 3), pipeline.py (Eq. 4)
│   ├── models/train_rf.py    # Random Forest training (n_estimators=100, max_depth=10, profile-based split)
│   └── enforcement/          # bridge_setup.sh (transparent bridge), nftables_setup.sh (O(1) sets)
├── attack_generation/        # hping3 flood profiles and Scapy scan / shaped-flow generators
├── data/
│   ├── live/                 # Bidirectional live dataset + profile-based split indices (CC BY 4.0)
│   └── public/               # Download script for N-BaIoT and CICIoT2023
├── experiments/              # Scripts behind the paper's tables (see experiments/README.md)
├── figures/                  # make_figs.py -> paper Figures 3-5 and supplementary S1-S3
├── results/                  # Raw experiment outputs (csv/json)
├── models/                   # Trained models (.joblib, scikit-learn 1.8.0)
└── tests/                    # Unit tests for Eq. 1-4 and Algorithm 1, plus a replay integration test
```

## Quick start (any computer, no hardware needed)

Python 3.11–3.13 is required. Use the pinned versions, because the released models were saved with scikit-learn 1.8.0.

```bash
git clone https://github.com/mustafagasimzada/Bidirectional-IoT-Gateway.git
cd Bidirectional-IoT-Gateway
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

# 1. Run the test suite (Eq. 1-4, Algorithm 1, released models)
python -m pytest -q tests

# 2. Replay the released dataset through the exact decision function the gateway uses
python -m src.gateway --replay data/live/inbound.csv  --direction inbound
python -m src.gateway --replay data/live/outbound.csv --direction outbound

# 3. Reproduce the ablation (Table 12) and the figures
python experiments/ablation.py
python figures/make_figs.py
```

Replay prints the block rate per device or attack profile, then the overall TPR and FPR.

## Deploying on a Raspberry Pi 4

**Tested setup:** Raspberry Pi 4 Model B (4 GB) running Raspberry Pi OS Bookworm (64-bit, Python 3.11) with nftables installed. `eth0` faces the untrusted upstream network. `wlan0` serves the protected IoT devices as an access point (hostapd). A Wi-Fi interface in client mode cannot be bridged.

```bash
sudo apt install -y nftables libpcap0.8 python3-venv
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

# 1. Transparent bridge eth0 <-> wlan0  (creates br0)
sudo ./src/enforcement/bridge_setup.sh up eth0 wlan0 br0

# 2. Kernel enforcement: bridge-family table "nids_filter" with sets blocked_in and quarantined
sudo ./src/enforcement/nftables_setup.sh install

# 3. Start the gateway: dry-run first (prints nft commands, blocks nothing) ...
sudo .venv/bin/python -m src.gateway --iface br0 --device-ip 192.168.50.10 \
     --allow 192.168.50.1 --dry-run --log decisions.jsonl

# ... then enforce for real
sudo .venv/bin/python -m src.gateway --iface br0 --device-ip 192.168.50.10 \
     --allow 192.168.50.1 --log decisions.jsonl

# Inspect / tear down
sudo ./src/enforcement/nftables_setup.sh status
sudo ./src/enforcement/nftables_setup.sh uninstall
sudo ./src/enforcement/bridge_setup.sh down br0
```

The gateway follows Algorithm 1:

| Traffic | Decision | Kernel action |
|---|---|---|
| `dst == device-ip` (inbound) | Attack | Every source IP in that window is added to `blocked_in` |
| `src == device-ip` (outbound) | Botnet behaviour | The device IP is added to `quarantined` |

Entries expire automatically: `BLOCK_TIMEOUT` defaults to 5 minutes and `QUARANTINE_TIMEOUT` to 10 minutes. `--allow` lists addresses that must never be blocked, such as the upstream router. Use it, so that a spoofed flood cannot make the gateway cut off its own uplink. `--log` writes one JSON line per window with the features, the RF probability, the rules that fired and any guard veto.

To generate test traffic in a lab, see `attack_generation/` (hping3 floods, Scapy scans). Only run these tools against equipment you own.

> **Note on the nftables listing in the paper (Section 5.4).** The paper shows the two sets in a simplified `ip`-family table with `input`/`output` chains. Bridged frames do not pass those hooks unless `br_netfilter` is loaded. For that reason this implementation keeps the same set names and semantics, but places them in a `bridge`-family table at the `forward` hook. That hook sees every frame crossing `br0`.

## Reproducing the paper

| Paper item | Where | Status |
|---|---|---|
| Eq. 1 features, Eq. 2 rules, Eq. 3 guard, Eq. 4 decision | `src/features`, `src/detection` | ✅ Implemented and unit-tested (`tests/`) |
| Algorithm 1 (detection + enforcement) | `src/gateway.py`, `src/enforcement/` | ✅ Implemented; the ruleset is validated with `nft -c` in CI |
| Table 4 (Stage 1, N-BaIoT) | `results/camera_*.csv`, `results/leave_one_device_out_*.csv` | ⚠️ Results are published; the training script is not yet in the repo |
| Table 5 (Stage 2, CICIoT2023) | `experiments/01`–`05`, `data/public/download_datasets.sh` | ✅ Scripts are published; the dataset must be downloaded (~13 GB) |
| Tables 6–8 (live dataset) | `data/live/` | ⚠️ Partial release (see below) |
| Tables 10–11, Figure 4 (feature importance) | `src/models/train_rf.py`, `experiments/feature_importance.py` | ⚠️ Computed on the partial release; differs from the paper |
| Table 12, Figure 5 (ablation) | `experiments/ablation.py` | ⚠️ Computed on the partial release; differs from the paper |
| Tables 13–14 (on-device TPR/FPR/CPU) | Measured on the Raspberry Pi 4 testbed | ⚠️ Raw on-device logs are not included; `src/gateway.py --log` records them |
| Figure 3 (rate–size plane) | `figures/make_figs.py` | ✅ Generated from `data/live/inbound.csv` |

**Partial live-dataset release.** The paper's live dataset contains 25,000 normal and 15,000 attack inbound rows (Tables 6–7), plus 15,000 normal and 20,000 attack outbound rows (Table 8). The files currently in `data/live/` contain:

| File | Normal rows | Attack rows | Notes |
|---|---|---|---|
| `inbound.csv` | 13,000 | 6,000 | Camera: 5,000 rows; every other profile: 2,000 |
| `outbound.csv` | 6,000 | 8,000 | 2,000 rows per profile |

The released profile-based split holds out these profiles:

- Inbound: `normal_speaker` and `attack_syn_real`
- Outbound: `outbound_doorbell` and `outbound_attack`

On this release, the released models give the following ablation results on the held-out profiles (`results/ablation_*.csv`):

| Direction | Rules only | RF only | Combined |
|---|---|---|---|
| Inbound | 99.90% TPR, 0% FPR | 99.15% TPR, 0% FPR | 99.90% TPR, 0% FPR |
| Outbound | 99.85% TPR, 0% FPR | 99.85% TPR, 0% FPR | 99.85% TPR, 0% FPR |

These numbers differ from the paper's Table 12, which reports 88.5% / 99.8% / 100% TPR and an RF false positive on the 4K camera. The 4K camera is not among the held-out profiles in this split. The full capture set and the paper's exact split indices will be added so that Tables 10–12 can be reproduced exactly.

**Known data notes.**

- `outbound.csv` rows 6000–6002, at the start of `outbound_attack_v3.csv`, are labelled attack but have streaming-like statistics: 1,042 B packets, SYN ratio 0, one destination. They are most likely captured before the flood started. The large-payload guard vetoes them, which accounts for the 0.15% outbound miss.
- 149 inbound attack windows have a mean packet size between 60 and 88 B, which is slightly above the "≤ 60 B" stated in Section 5.3. The guard's soundness argument still holds, because it only fires at ≥ 1,000 B.

## Citation

If you use this code or dataset, please cite:

```bibtex
@inproceedings{gasimzada2026bidirectional,
  author    = {Gasimzada, Mustafa and Badalov, Mulkum},
  title     = {Bidirectional Edge-Based {IoT} Security Gateway: Simultaneous Inbound {DDoS} Protection
               and Outbound Botnet Detection on {Raspberry Pi} 4},
  booktitle = {Proceedings of the 14th International Conference on Information Technology: IoT and Smart City (ICIT '26)},
  year      = {2026},
  address   = {Shanghai, China},
  publisher = {ACM},
  note      = {To appear}
}
```

Machine-readable metadata is available in [`CITATION.cff`](CITATION.cff). GitHub's "Cite this repository" button uses it.

## Acknowledgments

The authors thank Prof. Dr. Ertan Onur (Middle East Technical University) and the Wireless Systems, Networks & Cybersecurity (WINS) Lab for their contributions and support.

## License

- Code: [MIT](LICENSE)
- Dataset (`data/live/`): [CC BY 4.0](DATA_LICENSE)
- Public benchmarks (N-BaIoT, CICIoT2023) remain under their own licenses and are not redistributed here.
