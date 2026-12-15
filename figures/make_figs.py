"""
figures/make_figs.py

Generates the paper's data figures (numbering as in the ICIT '26 paper)
plus three supplementary figures. Figure 1 (architecture) is a manually
authored asset (figures/architecture.svg / .png).

Paper figures
-------------
Figure 3 -- Inbound traffic in the (packet-rate, packet-size) plane, log-log,
            with the rule gates of Eq. 2 (rate >= 300 pkt/s, size <= 300 B).
            Source: data/live/inbound.csv (every released window).
Figure 4 -- Random Forest feature importance, inbound vs. outbound (Tables 10-11).
            Source: results/feature_importance_{inbound,outbound}_live.csv
            (written by src/models/train_rf.py).
Figure 5 -- Ablation: rules only vs. RF only vs. combined (Table 12): TPR and FPR.
            Source: results/ablation_{inbound,outbound}.csv
            (written by experiments/ablation.py).

Figures 4 and 5 are computed from the models and data released in this
repository; see README.md ("Reproducibility status") for how they compare
with the paper's published values.

Supplementary figures (earlier N-BaIoT-stage analyses)
------------------------------------------------------
Figure S1 -- Feature count vs. detection performance (camera device).
            Source: results/camera_feature_reduction_results_sorted.csv
Figure S2 -- Leave-one-device-out generalisation.
            Source: results/leave_one_device_out_results.csv
Figure S3 -- Feature importance, offline 115-feature vs. live 7-feature set.
            Source: results/camera_top_features.csv,
                    results/live_decision_tree_feature_importance.csv

Usage
-----
    python figures/make_figs.py
    python figures/make_figs.py --results-dir results --data-dir data/live --out-dir figures
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt
import pandas as pd


def make_figure3_feature_reduction(results_dir: str, out_dir: str) -> str:
    path = os.path.join(results_dir, "camera_feature_reduction_results_sorted.csv")
    df = pd.read_csv(path)

    fig, ax = plt.subplots(figsize=(8, 5))

    for model_name, group in df.groupby("Model"):
        group = group.sort_values("Feature Count")
        ax.plot(
            group["Feature Count"],
            group["F1-score"],
            marker="o",
            label=model_name,
        )

    ax.set_xlabel("Number of features used")
    ax.set_ylabel("F1-score")
    ax.set_title("Figure S1 — Feature count vs. detection performance (camera dataset)")
    ax.legend(title="Model")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path = os.path.join(out_dir, "figS1_feature_reduction.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def make_figure4_leave_one_device_out(results_dir: str, out_dir: str) -> str:
    path = os.path.join(results_dir, "leave_one_device_out_results.csv")
    df = pd.read_csv(path)
    df = df.sort_values("F1-score")

    fig, ax = plt.subplots(figsize=(9, 5))

    x = range(len(df))
    width = 0.25

    ax.bar([i - width for i in x], df["Accuracy"], width=width, label="Accuracy")
    ax.bar(list(x), df["Recall"], width=width, label="Recall")
    ax.bar([i + width for i in x], df["F1-score"], width=width, label="F1-score")

    ax.set_xticks(list(x))
    ax.set_xticklabels(df["Test Device"], rotation=30, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0.99, 1.001)  # zoom in: all values are near-ceiling for this dataset
    ax.set_title("Figure S2 — Leave-one-device-out generalization")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    out_path = os.path.join(out_dir, "figS2_leave_one_device_out.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def make_figure5_feature_importance(results_dir: str, out_dir: str, top_n: int = 10) -> str:
    offline_path = os.path.join(results_dir, "camera_top_features.csv")
    live_path = os.path.join(results_dir, "live_decision_tree_feature_importance.csv")

    offline_df = pd.read_csv(offline_path).sort_values("Importance", ascending=False).head(top_n)
    live_df = pd.read_csv(live_path).sort_values("Importance", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].barh(offline_df["Feature"][::-1], offline_df["Importance"][::-1], color="#4C72B0")
    axes[0].set_title(f"Top {top_n} features — N-BaIoT-style camera dataset (115 features)")
    axes[0].set_xlabel("Importance")

    axes[1].barh(live_df["Feature"][::-1], live_df["Importance"][::-1], color="#55A868")
    axes[1].set_title("All 7 features — live dataset")
    axes[1].set_xlabel("Importance")

    fig.suptitle("Figure S3 — Feature importance: offline vs. live feature sets")
    fig.tight_layout()

    out_path = os.path.join(out_dir, "figS3_offline_vs_live_importance.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------
# Paper figures 3-5
# --------------------------------------------------------------------------
NORMAL_COLOR = "#257de0"   # validated categorical slot 1 (blue)
ATTACK_COLOR = "#f47230"   # validated categorical slot 2 (orange)
TEXT = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED)


def _profile_name(source_file: str) -> str:
    names = {
        "normal_camera": "4K IP camera", "normal_doorbell": "Video doorbell",
        "normal_speaker": "Smart speaker", "normal_thermostat": "Thermostat",
        "normal_bulb": "Smart bulb", "attack_syn_real": "SYN flood (real IP)",
        "attack_syn_rand": "SYN flood (rand-src)", "attack_udp": "UDP flood (rand-src)",
    }
    for key, label in names.items():
        if source_file.startswith(key):
            return label
    return source_file


def make_paper_figure3_rate_size(data_dir: str, out_dir: str) -> str:
    df = pd.read_csv(os.path.join(data_dir, "inbound.csv"))
    df = df[(df["packet_rate_1s"] > 0) & (df["avg_packet_size_1s"] > 0)]

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for label, color, name in ((0, NORMAL_COLOR, "Normal (emulated devices)"), (1, ATTACK_COLOR, "Attack (hping3 floods)")):
        part = df[df["label"] == label]
        ax.scatter(part["packet_rate_1s"], part["avg_packet_size_1s"], s=9, alpha=0.35,
                   color=color, edgecolors="none", label=name)

    # Attack region of Eq. 2: rate >= 300 and size <= 300.
    ax.axvline(300, color=MUTED, linestyle="--", linewidth=1)
    ax.axhline(300, color=MUTED, linestyle="--", linewidth=1)
    ax.text(310, 22, "rate ≥ 300 pkt/s and size ≤ 300 B\n(attack region, Eq. 2)", color=TEXT, fontsize=8, va="bottom")

    for source, part in df[df["label"] == 0].groupby("source_file"):
        x, y = part["packet_rate_1s"].median(), part["avg_packet_size_1s"].median()
        ax.annotate(_profile_name(source), (x, y), xytext=(6, 6), textcoords="offset points",
                    fontsize=8, color=TEXT)
    attack = df[df["label"] == 1]
    ax.annotate("SYN (real IP), SYN (rand-src),\nUDP (rand-src) floods",
                (attack["packet_rate_1s"].median(), attack["avg_packet_size_1s"].median()),
                xytext=(-20, 12), textcoords="offset points", fontsize=8, color=TEXT, ha="center")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(15, 3000)
    ax.set_xlabel("packet_rate_1s (packets/s, log)", color=TEXT)
    ax.set_ylabel("avg_packet_size_1s (bytes, log)", color=TEXT)
    ax.set_title("Figure 3 — Inbound windows in the (rate, size) plane", color=TEXT, loc="left")
    _style(ax)
    ax.legend(frameon=False, loc="lower left", markerscale=2)
    fig.tight_layout()
    out_path = os.path.join(out_dir, "fig3_rate_size_plane.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def make_paper_figure4_importance(results_dir: str, out_dir: str) -> str:
    inbound = pd.read_csv(os.path.join(results_dir, "feature_importance_inbound_live.csv"))
    outbound = pd.read_csv(os.path.join(results_dir, "feature_importance_outbound_live.csv"))
    rename = {"unique_src_ips_1s": "unique_ips_1s", "unique_dst_ips_1s": "unique_ips_1s"}
    inbound["feature"] = inbound["feature"].replace(rename)
    outbound["feature"] = outbound["feature"].replace(rename)
    merged = inbound.merge(outbound, on="feature", suffixes=("_in", "_out"))
    merged = merged.sort_values("importance_in")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    y = range(len(merged))
    h = 0.38
    ax.barh([i + h / 2 + 0.01 for i in y], merged["importance_in"] * 100, height=h, color=NORMAL_COLOR, label="Inbound RF")
    ax.barh([i - h / 2 - 0.01 for i in y], merged["importance_out"] * 100, height=h, color=ATTACK_COLOR, label="Outbound RF")
    ax.set_yticks(list(y))
    ax.set_yticklabels(merged["feature"], color=TEXT)
    ax.set_xlabel("Gini importance (%)", color=TEXT)
    ax.set_title("Figure 4 — RF feature importance, inbound vs. outbound", color=TEXT, loc="left")
    _style(ax)
    ax.grid(False, axis="y")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    out_path = os.path.join(out_dir, "fig4_feature_importance.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def make_paper_figure5_ablation(results_dir: str, out_dir: str) -> str:
    frames = [pd.read_csv(os.path.join(results_dir, f"ablation_{d}.csv")) for d in ("inbound", "outbound")]
    df = pd.concat(frames)
    order = ["rules_only", "rf_only", "combined"]
    labels = ["Rules only", "RF only", "Combined\n(+ guard)"]

    # Dot plot rather than bars: values sit near 100% / 0%, and bars would
    # need a zero baseline that hides every difference.
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    panels = ((axes[0], "recall", "(a) True-positive rate (%)"),
              (axes[1], "false_positive_rate", "(b) False-positive rate (%)"))
    for ax, metric, title in panels:
        for j, (direction, color) in enumerate((("inbound", NORMAL_COLOR), ("outbound", ATTACK_COLOR))):
            part = df[df["direction"] == direction].set_index("configuration").reindex(order)
            ys = [i + (0.15 if j == 0 else -0.15) for i in range(len(order))]
            vals = part[metric] * 100
            ax.scatter(vals, ys, s=64, color=color, edgecolors="white", linewidths=2,
                       zorder=3, label=direction.capitalize())
            for x, y, v in zip(vals, ys, vals):
                ax.annotate(f"{v:.2f}", (x, y), xytext=(8, -3), textcoords="offset points", fontsize=8, color=TEXT)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(labels, color=TEXT)
        ax.invert_yaxis()
        ax.set_title(title, color=TEXT, loc="left", fontsize=10)
        _style(ax)
        ax.grid(False, axis="y")
    lo = min(95.0, (df["recall"] * 100).min() - 1)
    axes[0].set_xlim(lo, 100.8)
    axes[1].set_xlim(-0.05, max(1.0, (df["false_positive_rate"] * 100).max() * 1.5))
    axes[1].set_yticklabels([])
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper right", ncol=2)
    fig.suptitle("Figure 5 — Ablation on held-out profiles", color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    out_path = os.path.join(out_dir, "fig5_ablation.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the paper's Figures 3-5 and supplementary Figures S1-S3.")
    parser.add_argument("--data-dir", default="data/live", help="Directory with inbound.csv/outbound.csv (default: data/live)")
    parser.add_argument("--results-dir", default="results", help="Directory containing raw result CSVs (default: results)")
    parser.add_argument("--out-dir", default="figures", help="Directory to write generated PNGs to (default: figures)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    generated = [
        make_paper_figure3_rate_size(args.data_dir, args.out_dir),
        make_paper_figure4_importance(args.results_dir, args.out_dir),
        make_paper_figure5_ablation(args.results_dir, args.out_dir),
    ]
    generated.append(make_figure3_feature_reduction(args.results_dir, args.out_dir))
    generated.append(make_figure4_leave_one_device_out(args.results_dir, args.out_dir))
    generated.append(make_figure5_feature_importance(args.results_dir, args.out_dir))

    print("Generated figures:")
    for path in generated:
        print(f" - {path}")


if __name__ == "__main__":
    main()
