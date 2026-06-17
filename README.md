# Bidirectional Edge-Based IoT Security Gateway

**Simultaneous Inbound DDoS Protection and Outbound Botnet Detection on Raspberry Pi 4**

Mustafa Gasimzada, Mulkum Badalov — Middle East Technical University, Ankara, Turkey
*ICIT '26, Shanghai, China*

## Abstract

The proliferation of IoT devices has introduced critical security vulnerabilities exploited by botnets such as Mirai and Gafgyt. Existing detection approaches address either inbound attacks against IoT devices or outbound botnet behaviour from compromised devices — but not both on the same resource-constrained edge node. This repository implements a bidirectional, edge-based Network Intrusion Detection System (NIDS) deployed on a Raspberry Pi 4 as a transparent Layer 2/3 bridge that inspects inbound and outbound traffic in real time and enforces mitigation at the kernel level (nftables).

The system pairs a per-direction Random Forest classifier with a lightweight, deterministic rule engine and a large-payload guard (Eq. 1–4 / Algorithm 1 in the paper) so that the components compensate for one another's characteristic failure modes: the classifier maximises recall, the rules add deterministic coverage for randomised-source floods, and the guard caps the false-positive cost on high-bitrate legitimate video traffic.

## Three-stage evaluation

1. **Stage 1 — N-BaIoT offline baseline**: 99.996% accuracy (Decision Tree, 5 features, stratified 5-fold CV) — `experiments/` stage-1 scripts, `results/leave_one_device_out_*.csv`, `results/camera_*` files.
2. **Stage 2 — CICIoT2023 extended evaluation**: Random Forest F1 = 0.9920 under a leakage-resistant file-based split across 105 IoT devices (Experiments A/B/C) — `experiments/01-05_*.py`.
3. **Stage 3 — Bidirectional live deployment**: a purpose-built dataset collected on physical Raspberry Pi 4 hardware. A seven-feature Random Forest combined with the rule engine and large-payload guard detects all injected inbound flood types (100% TPR / 0% FPR) and 94–100% of simulated outbound botnet traffic, at 0–0.5% false-positive rate, while the detector consumes under 9% average CPU — `data/live/`, `src/`, `experiments/ablation.py`, `experiments/feature_importance.py`.

The outbound results are an explicit, controlled feasibility study using self-generated attack traffic (hping3/Scapy) rather than real malware (see Section 8.1 / Section 10 of the paper for the construct-validity discussion).

## Repository structure

```
bidirectional-iot-gateway/
├── data/
│   ├── live/          # Purpose-built bidirectional dataset (inbound/outbound, normal/attack)
│   └── public/         # Scripts to download public reference datasets (N-BaIoT, CICIoT2023)
├── src/
│   ├── features/        # Real-time 7-feature extraction, 1s sliding window (Eq. 1)
│   ├── detection/        # Rule engine (Fig. 2), large-payload guard (Eq. 3), combined pipeline (Eq. 4 / Algorithm 1)
│   ├── models/          # Random Forest training (n_estimators=100, max_depth=10)
│   └── enforcement/       # nftables (O(1) kernel blocking) and bridge setup scripts
├── attack_generation/     # hping3 flood profiles and Scapy scan/shaped-flow generators
├── experiments/         # Scripts reproducing the paper's tables (N-BaIoT, CICIoT2023, ablation, feature importance)
├── figures/           # Figure generation scripts (architecture, feature-reduction, ablation, importance)
├── results/           # Raw experiment outputs (csv/json) underlying the paper's tables
└── models/            # Trained Random Forest model artifacts (.joblib)
```

## Key design points (from the paper)

- **Seven flow-level features**, one-second sliding windows: `packet_count_1s`, `byte_count_1s`, `avg_packet_size_1s`, `avg_interarrival_1s`, `packet_rate_1s`, a direction-specific unique-IP count (`unique_src_ips_1s` inbound / `unique_dst_ips_1s` outbound), and `syn_ratio_1s`. See [`data/live/DATA_DICTIONARY.md`](data/live/DATA_DICTIONARY.md) and Table 2 / Eq. 1 of the paper.
- **Combined decision** `D(x) = (RF(x) ∨ R(x)) ∧ ¬G(x)`: the Random Forest verdict is unioned with the deterministic rule predicate, then vetoed by the large-payload guard, which is sound by construction (every attack window observed has `avg_packet_size_1s ≤ 60 B`, so the guard can only remove false positives, never mask a real flood). See `src/detection/pipeline.py` and Eq. 4 / Algorithm 1.
- **O(1) kernel enforcement**: inbound source IPs are blocked, and outbound-compromised devices are dynamically quarantined, via nftables named sets with timeout-bearing entries, giving constant-time enforcement independent of blocklist size. See `src/enforcement/nftables_setup.sh` and Table 3.
- **Direction-specific models**: inbound detection relies most on `syn_ratio_1s`; outbound detection relies most on `avg_packet_size_1s` — an empirically confirmed asymmetry (Tables 10–11, Section 8.5–8.6) that motivates training separate per-direction Random Forests rather than one shared classifier.

## Installation

```bash
git clone https://github.com/<your-username>/bidirectional-iot-gateway.git
cd bidirectional-iot-gateway
pip install -r requirements.txt
```

## Data

See [`data/live/DATA_DICTIONARY.md`](data/live/DATA_DICTIONARY.md) for the full feature schema (Table 2). The paper's reported live dataset comprises 25,000 normal / 15,000 attack inbound rows across five device profiles (Table 6–7) and 15,000 normal / 20,000 attack outbound rows across three normal profiles and four attack types (Table 8). The CSVs currently published in `data/live/` (`inbound.csv`: 13,000 normal / 6,000 attack; `outbound.csv`: 6,000 normal / 8,000 attack) reflect the capture batches released so far and will be extended toward the full reported counts; see the data dictionary for label semantics and provenance (`source_file` column).

Profile-based train/test splits — so that held-out evaluation never scores a model on a device/attack profile it was trained on — are provided under `data/live/splits/` (regenerate with `data/live/splits/generate_splits.py`).

Public reference datasets (N-BaIoT, CICIoT2023) can be fetched via `data/public/download_datasets.sh`.

See [`experiments/README.md`](experiments/README.md) for a map between the numbered experiment scripts and the paper's stages/tables.

## Citation

If you use this code or dataset, please cite the paper as described in [`CITATION.cff`](CITATION.cff).

## License

- Code: [MIT License](LICENSE)
- Dataset: [CC BY 4.0](DATA_LICENSE)
