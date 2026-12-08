"""
Plot validation CER vs. epoch for all models from their TensorBoard logs,
for the report.

Saves:
  results/val_cer_curves.pdf  (vector, use this in the LaTeX report)
  results/val_cer_curves.png  (300 dpi, for slides / quick viewing)
  results/val_cer_per_epoch.csv

Usage (from the repo root, with the emg2qwerty env active):
    python scripts/plot_cer.py

If you moved the run folders, edit RUNS below to point at them.
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs" / "2026-12-02"
OUT_DIR = ROOT / "results"

# (label, run folder, color, line style). Baseline is a neutral gray dashed
# reference line; the three new models use the first three categorical slots.
RUNS = [
    ("TDS baseline", LOGS / "13-37-55", "#8c8c8c", "--"),
    ("Dilated CNN", LOGS / "14-59-46", "#257de0", "-"),
    ("BiLSTM", LOGS / "16-25-54", "#f47230", "-"),
    ("CNN+LSTM", LOGS / "18-19-53", "#00b894", "-"),
]
MARKERS = ["s", "o", "^", "D"]  # secondary encoding for print / color vision


def load_val_cer(run_dir: Path) -> list[float]:
    """Return val/CER for each training epoch, in order."""
    event_files = sorted(run_dir.glob("lightning_logs/**/events.out.tfevents.*"))
    if not event_files:
        raise FileNotFoundError(f"No TensorBoard logs found under {run_dir}")

    values = []  # (wall_time, value)
    for event_file in event_files:
        acc = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        acc.Reload()
        if "val/CER" in acc.Tags()["scalars"]:
            values += [(e.wall_time, e.value) for e in acc.Scalars("val/CER")]
    values.sort()

    # The final validate() call after training logs one extra val/CER point;
    # keep only one point per training epoch.
    config = yaml.safe_load(
        (run_dir / "hydra_configs" / "config.yaml").read_text(encoding="utf-8")
    )
    max_epochs = int(config["trainer"]["max_epochs"])
    return [v for _, v in values[:max_epochs]]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    curves = {label: load_val_cer(run_dir) for label, run_dir, _, _ in RUNS}

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b0b0b0",
            "axes.labelcolor": "#333333",
            "xtick.color": "#555555",
            "ytick.color": "#555555",
        }
    )
    # Two panels with one y-axis each: (a) the whole run, (b) a zoom on the
    # last 20 epochs, where the models separate.
    fig, (ax_full, ax_zoom) = plt.subplots(
        1, 2, figsize=(5.5, 2.6), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    n_epochs = max(len(c) for c in curves.values())
    zoom_start = n_epochs // 2

    for ax in (ax_full, ax_zoom):
        for (label, _, color, style), marker in zip(RUNS, MARKERS):
            cer = curves[label]
            epochs = list(range(len(cer)))
            best_epoch = min(epochs, key=lambda e: cer[e])
            ax.plot(
                epochs,
                cer,
                color=color,
                linestyle=style,
                linewidth=1.6,
                marker=marker,
                markersize=3.5,
                markevery=5,
                label=f"{label} (best {cer[best_epoch]:.1f}%)",
            )
            # Star = best epoch (the checkpoint used for testing).
            ax.plot(
                best_epoch,
                cer[best_epoch],
                marker="*",
                markersize=10,
                color=color,
                markeredgecolor="white",
                markeredgewidth=0.8,
                zorder=5,
            )
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Epoch")

    # (a) Whole run. Epoch-0 CER is >1000% (untrained model), so clip the view.
    ax_full.set_ylim(0, 100)
    ax_full.set_xlim(-0.5, n_epochs - 0.5)
    ax_full.set_ylabel("Validation CER (%)")
    ax_full.set_title("(a) Full training", fontsize=9, loc="left")
    ax_full.legend(frameon=False, loc="upper right", fontsize=6.5)

    # (b) Zoom on the second half of training.
    tail = [v for c in curves.values() for v in c[zoom_start:]]
    ax_zoom.set_xlim(zoom_start - 0.5, n_epochs - 0.5)
    ax_zoom.set_ylim(max(0, min(tail) - 1), min(100, max(tail) + 1.5))
    ax_zoom.set_title(f"(b) Epochs {zoom_start}\u2013{n_epochs - 1}", fontsize=9, loc="left")

    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"val_cer_curves.{ext}", dpi=300)
    print(f"Saved {OUT_DIR / 'val_cer_curves.pdf'} and .png")

    # Per-epoch numbers, handy for tables / checking.
    with open(OUT_DIR / "val_cer_per_epoch.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch"] + list(curves))
        n = max(len(c) for c in curves.values())
        for e in range(n):
            writer.writerow(
                [e] + [f"{c[e]:.2f}" if e < len(c) else "" for c in curves.values()]
            )
    print(f"Saved {OUT_DIR / 'val_cer_per_epoch.csv'}")

    for label, cer in curves.items():
        best = min(range(len(cer)), key=lambda e: cer[e])
        print(f"  {label:<14} best val CER {cer[best]:.2f}% at epoch {best}")


if __name__ == "__main__":
    main()
