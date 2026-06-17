# Data Dictionary — `data/live/`

This document describes the schema of the live-collected dataset
(`inbound.csv`, `outbound.csv`) used to train and evaluate the gateway's
detection pipeline. It corresponds to **Table 2** in the paper.

## Overview

Each row represents one **1-second traffic window** observed at the
gateway, summarized into 7 numerical features plus a binary label. Windows
are produced by `src/features/extractor.py` (see Eq. 1) from raw packet
capture, either live (via scapy) or from the synthetic traffic generated
by the scripts in `attack_generation/`.

Two CSVs are provided, one per traffic direction, because the gateway
runs two independent Random Forest models (see `src/models/train_rf.py`):

- `inbound.csv` — traffic arriving at the gateway from the WAN/upstream
  side (i.e., traffic directed at devices behind the gateway).
- `outbound.csv` — traffic leaving the gateway toward the WAN/upstream
  side (i.e., traffic originated by devices behind the gateway, including
  outbound botnet-style activity).

## Columns

| # | Column | Type | Description |
|---|--------|------|--------------|
| 1 | `packet_count_1s` | int | Number of packets observed in the 1-second window. |
| 2 | `byte_count_1s` | int | Total payload + header bytes observed across all packets in the window. |
| 3 | `avg_packet_size_1s` | float | `byte_count_1s / packet_count_1s`. Mean packet size in bytes. |
| 4 | `avg_interarrival_1s` | float | Mean time (seconds) between consecutive packet arrivals within the window. |
| 5 | `packet_rate_1s` | float | `packet_count_1s` normalized to a 1-second window (packets/sec). Equal to `packet_count_1s` since the window length is fixed at 1s, but kept as a separate feature for clarity and to support variable window lengths in future work. |
| 6 | `unique_src_ips_1s` (inbound) / `unique_dst_ips_1s` (outbound) | int | Number of **distinct source IPs** seen in the window (inbound direction), or number of **distinct destination IPs** contacted in the window (outbound direction). High values are a strong indicator of scanning, distributed flooding, or botnet-style fan-out behavior. |
| 7 | `syn_ratio_1s` | float | Fraction of packets in the window with the TCP SYN flag set (range 0.0–1.0). High values indicate SYN-flood-style activity. |
| 8 | `label` | int | Ground-truth class: `0` = normal/benign traffic, `1` = attack traffic. |
| 9 | `source_file` | string | Provenance column identifying which raw capture file the row originated from (e.g. `normal_camera_v3.csv`, `attack_udp_v3.csv`). Not used as a model feature; kept for traceability and dataset auditing only. |

## Label semantics

- **Normal (`label = 0`)**: traffic captured from benign IoT device
  behavior under normal operating conditions (e.g. camera streaming,
  doorbell idle/ring events, smart bulb control traffic, thermostat
  reporting, speaker streaming).
- **Attack (`label = 1`)**: traffic generated during simulated attacks,
  including SYN floods (real and randomized source IPs), UDP floods, and
  outbound scan/flood patterns consistent with botnet-style behavior. See
  `attack_generation/` for the scripts used to generate this traffic.

## Known data notes

- One raw capture file used during outbound data collection
  (`outbound_attack_rand_v3.csv`) originally recorded the diversity
  feature under the column name `unique_src_ips_1s` instead of
  `unique_dst_ips_1s`. This has been normalized to `unique_dst_ips_1s`
  when building `outbound.csv` so that the column schema is consistent
  across the entire file (see the compatibility-fix logic referenced in
  `experiments/10_train_outbound_v4_raw_and_dedup_models.py`).
- Row counts per file are not perfectly balanced across device types;
  this reflects the actual duration/volume of each capture session rather
  than artificial resampling. Class balancing (if required) is handled
  at training time (see `class_weight="balanced"` in the training
  scripts under `experiments/`).

## Splits

Profile-based train/test index files are provided under
`data/live/splits/` to support reproducible evaluation that does not leak
device-specific traffic patterns between train and test sets (e.g.
leave-one-device-out style evaluation, consistent with
`results/leave_one_device_out_results.csv`).
