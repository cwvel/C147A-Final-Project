"""Evaluate fixed electrode masks on the trained CNN + BiLSTM and summarize CER."""

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "models/final_run/checkpoints/epoch=142-step=17160.ckpt"
ALL_CHANNELS = tuple(range(16))
CSV_FIELDS = (
    "electrodes_per_wrist",
    "keep_channels",
    "ablated_channels",
    "val_cer_pct",
    "test_cer_pct",
    "test_delta_pp",
)


def evaluate(
    checkpoint: Path, dataset_root: Path, run_dir: Path, keep_channels: tuple[int, ...]
) -> tuple[float, float]:
    run_dir.mkdir()
    results_file = run_dir / "metrics.json"
    log_file = run_dir / "terminal.log"
    command = [
        sys.executable,
        "-m",
        "emg2qwerty.train",
        "model=cnn_lstm_ctc",
        "user=single_user",
        "train=False",
        f"checkpoint={json.dumps(str(checkpoint))}",
        f"dataset.root={json.dumps(str(dataset_root))}",
        "trainer.accelerator=cpu",
        "trainer.devices=1",
        "decoder=ctc_greedy",
        "+trainer.logger=false",
        "+trainer.enable_progress_bar=false",
        f"hydra.run.dir={json.dumps(str(run_dir))}",
        f"+results_json={json.dumps(str(results_file))}",
    ]
    if keep_channels != ALL_CHANNELS:
        command.append(f"+keep_channels={json.dumps(keep_channels)}")

    with log_file.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(
            f"Evaluation for {list(keep_channels)} exited with {result.returncode}. "
            f"See {log_file}"
        )

    metrics = json.loads(results_file.read_text(encoding="utf-8"))
    return metrics["val_metrics"][0]["val/CER"], metrics["test_metrics"][0]["test/CER"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    channel_selection = parser.add_mutually_exclusive_group()
    channel_selection.add_argument(
        "--keep",
        action="append",
        nargs="+",
        type=int,
        metavar="INDEX",
        help="Zero-based electrodes to keep on both wrists. Repeat for each mask.",
    )
    channel_selection.add_argument(
        "--ablate",
        action="append",
        nargs="+",
        type=int,
        metavar="INDEX",
        help="Zero-based electrodes to zero on both wrists. Repeat for each mask.",
    )
    parser.add_argument(
        "--baseline", action="store_true", help="Include the unmasked model."
    )
    args = parser.parse_args()
    if not (args.keep or args.ablate or args.baseline):
        parser.error("Choose --ablate, --keep, or --baseline.")

    checkpoint = args.checkpoint.resolve()
    dataset_root = args.dataset_root.resolve()
    if not checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {checkpoint}")
    if not dataset_root.is_dir():
        parser.error(f"Dataset directory does not exist: {dataset_root}")

    masks = [ALL_CHANNELS] if args.baseline else []
    for indices in args.ablate or args.keep or []:
        selected = set(indices)
        if len(selected) != len(indices) or not selected.issubset(ALL_CHANNELS):
            parser.error("Each mask requires unique electrode indices from 0 through 15.")
        kept = set(ALL_CHANNELS) - selected if args.ablate else selected
        masks.append(tuple(sorted(kept)))
    masks = list(dict.fromkeys(masks))
    if ALL_CHANNELS in masks:
        masks.remove(ALL_CHANNELS)
        masks.insert(0, ALL_CHANNELS)

    run_stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output_dir = args.output_dir or ROOT / "results" / "channel_ablation" / run_stamp
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "cer.csv"
    print(f"Writing results to {csv_path}", flush=True)

    with csv_path.open("x", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(CSV_FIELDS)
        csv_file.flush()

        baseline_test_cer = None
        for run_number, keep_channels in enumerate(masks, start=1):
            run_dir = output_dir / f"{run_number:02d}-{len(keep_channels):02d}-channels"
            print(f"Evaluating {list(keep_channels)} on each wrist", flush=True)
            val_cer, test_cer = evaluate(
                checkpoint, dataset_root, run_dir, keep_channels
            )
            if keep_channels == ALL_CHANNELS:
                baseline_test_cer = test_cer
            delta = None if baseline_test_cer is None else test_cer - baseline_test_cer
            writer.writerow(
                (
                    len(keep_channels),
                    json.dumps(keep_channels),
                    json.dumps(sorted(set(ALL_CHANNELS) - set(keep_channels))),
                    val_cer,
                    test_cer,
                    delta,
                )
            )
            csv_file.flush()
            summary = f"Validation CER {val_cer:.2f}% | Test CER {test_cer:.2f}%"
            if delta is not None:
                summary += f" ({delta:+.2f} pp vs. baseline)"
            print(summary, flush=True)


if __name__ == "__main__":
    main()
