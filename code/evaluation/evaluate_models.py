"""Task 2: compare the original EuroSAT ResNet-18 with the compressed students.

Run from the project root (the folder that contains
load_eurosat_dense_checkpoint.py and train_distilled_students.py):

    python code/evaluation/evaluate_models.py

Optional settings:

    --models-dir compression_results   folder with *_fp32.pt and *_int8.pt2 files
    --output-dir task2_evaluation/results
    --runs 100 --warmup 20              latency repetitions (batch size 1)
    --skip-accuracy                     only measure efficiency (no dataset needed)

What is measured for every model
    Quality    : test accuracy, macro precision/recall/F1, per-class metrics,
                 confusion matrix
    Efficiency : parameters, deployable weight size, file size on disk,
                 MACs and operations per image, latency (batch 1),
                 estimated peak activation memory
"""

import argparse
import csv
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMPRESSION_DIR = PROJECT_ROOT / "code" / "compression"
sys.path.insert(0, str(COMPRESSION_DIR))

from train_distilled_students import StudentResNet18  # noqa: E402

CHECKPOINT_NAME = "eurosat_resnet18_dense_student_checkpoint.pt"
FP32_BYTES = 4
INT8_BYTES = 1


# --------------------------------------------------------------------------
# Loading models
# --------------------------------------------------------------------------

def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_teacher(checkpoint_path):
    """Rebuild the original ResNet-18 without loading the dataset."""
    from torchvision.models import resnet18

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    info = checkpoint["model"]
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, info["num_classes"])
    model.load_state_dict(info["state_dict"], strict=True)
    return model.eval(), checkpoint


def load_fp32_student(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = StudentResNet18(len(saved["classes"]), saved["width"])
    model.load_state_dict(saved["state_dict"])
    return model.eval(), saved["width"]


def load_int8_student(path):
    import torchao  # noqa: F401  (registers the quantized operators)

    return torch.export.load(str(path)).module()


def width_from_name(path):
    match = re.search(r"width_([0-9.]+)_", path.name)
    return float(match.group(1)) if match else None


def discover_models(models_dir, checkpoint_path):
    """Return a list of model entries: original + every student file found."""
    teacher, checkpoint = load_teacher(checkpoint_path)
    entries = [{
        "name": "ResNet-18 (original, FP32)",
        "kind": "fp32",
        "width": 1.0,
        "model": teacher,
        "reference": teacher,
        "file": checkpoint_path,
    }]

    fp32_by_width = {}
    for path in sorted(models_dir.glob("*_fp32.pt"), key=lambda p: -width_from_name(p)):
        model, width = load_fp32_student(path)
        fp32_by_width[width] = model
        entries.append({
            "name": f"Student w={width:g} (FP32)",
            "kind": "fp32",
            "width": width,
            "model": model,
            "reference": model,
            "file": path,
        })

    for path in sorted(models_dir.glob("*_int8.pt2"), key=lambda p: -width_from_name(p)):
        width = width_from_name(path)
        if width not in fp32_by_width:
            print(f"Skipping {path.name}: no matching FP32 student found.")
            continue
        entries.append({
            "name": f"Student w={width:g} (INT8)",
            "kind": "int8",
            "width": width,
            "model": load_int8_student(path),
            # INT8 keeps the same layers, so structure-based numbers
            # (parameters, MACs, activations) come from the FP32 twin.
            "reference": fp32_by_width[width],
            "file": path,
        })
    return entries, checkpoint


# --------------------------------------------------------------------------
# Efficiency measurements
# --------------------------------------------------------------------------

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def count_macs(model, image_size):
    """Multiply-accumulate operations of conv and linear layers for one image."""
    macs = 0

    def hook(layer, _inputs, output):
        nonlocal macs
        if isinstance(layer, nn.Conv2d):
            kernel = layer.kernel_size[0] * layer.kernel_size[1]
            macs += output.numel() * (layer.in_channels // layer.groups) * kernel
        elif isinstance(layer, nn.Linear):
            macs += output.numel() * layer.in_features

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, (nn.Conv2d, nn.Linear))]
    try:
        with torch.inference_mode():
            model.eval()(torch.zeros(1, 3, image_size, image_size))
    finally:
        for handle in handles:
            handle.remove()
    return macs


def deployable_weight_bytes(model, bytes_per_weight):
    """Weights a device really has to store, with BatchNorm folded into conv.

    Per conv/linear layer:
        weights            -> bytes_per_weight each (4 for FP32, 1 for INT8)
        bias (folded BN)   -> 4 bytes per output channel (kept in FP32/INT32)
        scale (INT8 only)  -> 4 bytes per output channel
    """
    total = 0
    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            out_channels = layer.weight.shape[0]
            total += layer.weight.numel() * bytes_per_weight
            total += out_channels * 4                      # bias
            if bytes_per_weight == INT8_BYTES:
                total += out_channels * 4                  # per-channel scale
    return total


def peak_activation_elements(model, image_size):
    """Estimate the largest number of activation values alive at one moment.

    For each layer we count: its input + its output + any tensor a residual
    block must keep for the skip connection. Weights are not included.
    """
    kept_for_skip = []
    peak = {"value": image_size * image_size * 3}

    def block_pre(_block, inputs):
        kept_for_skip.append(inputs[0].numel())

    def block_post(_block, _inputs, _output):
        kept_for_skip.pop()

    def leaf_hook(_layer, inputs, output):
        in_elems = sum(t.numel() for t in inputs if isinstance(t, torch.Tensor))
        live = in_elems + output.numel() + sum(kept_for_skip)
        peak["value"] = max(peak["value"], live)

    handles = []
    for module in model.modules():
        if type(module).__name__ == "BasicBlock":
            handles.append(module.register_forward_pre_hook(block_pre))
            handles.append(module.register_forward_hook(block_post))
        elif len(list(module.children())) == 0:
            handles.append(module.register_forward_hook(leaf_hook))
    try:
        with torch.inference_mode():
            model.eval()(torch.zeros(1, 3, image_size, image_size))
    finally:
        for handle in handles:
            handle.remove()
    return peak["value"]


def measure_latency(model, image_size, device, runs, warmup):
    """Median time in milliseconds for one image (batch size 1)."""
    model = model.to(device)
    sample = torch.randn(1, 3, image_size, image_size, device=device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    timings = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(sample)
        sync()
        for _ in range(runs):
            start = time.perf_counter()
            model(sample)
            sync()
            timings.append((time.perf_counter() - start) * 1000)
    return statistics.median(timings)


# --------------------------------------------------------------------------
# Quality measurements
# --------------------------------------------------------------------------

def predict(model, loader, device):
    labels_all, preds_all = [], []
    model = model.to(device)
    with torch.inference_mode():
        for images, labels in loader:
            preds_all.append(model(images.to(device)).argmax(dim=1).cpu())
            labels_all.append(labels)
    return torch.cat(labels_all), torch.cat(preds_all)


def quality_metrics(labels, preds, num_classes):
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for true, pred in zip(labels.tolist(), preds.tolist()):
        confusion[true, pred] += 1

    true_pos = confusion.diag().double()
    predicted = confusion.sum(dim=0).double()
    actual = confusion.sum(dim=1).double()
    precision = torch.where(predicted > 0, true_pos / predicted, torch.zeros_like(true_pos))
    recall = torch.where(actual > 0, true_pos / actual, torch.zeros_like(true_pos))
    denom = precision + recall
    f1 = torch.where(denom > 0, 2 * precision * recall / denom, torch.zeros_like(denom))

    return {
        "accuracy": true_pos.sum().item() / confusion.sum().item(),
        "macro_precision": precision.mean().item(),
        "macro_recall": recall.mean().item(),
        "macro_f1": f1.mean().item(),
        "per_class": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "f1": f1.tolist(),
        },
        "confusion_matrix": confusion.tolist(),
    }


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def pareto_flags(rows, cost_key):
    """A model is Pareto-optimal if no other model is both cheaper and more accurate."""
    flags = []
    for row in rows:
        dominated = any(
            other is not row
            and other[cost_key] <= row[cost_key]
            and other["accuracy"] >= row["accuracy"]
            and (other[cost_key] < row[cost_key] or other["accuracy"] > row["accuracy"])
            for other in rows
        )
        flags.append(not dominated)
    return flags


def save_table(rows, path):
    columns = [
        "name", "accuracy", "macro_f1", "macro_precision", "macro_recall",
        "parameters", "weight_kb", "file_kb", "macs_m", "ops_m",
        "latency_ms", "peak_activation_kb", "pareto_macs", "pareto_size",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in row.items() if k in columns})


def save_per_class(rows, classes, path):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "class", "precision", "recall", "f1"])
        for row in rows:
            if "per_class" not in row:
                continue
            per_class = row["per_class"]
            for i, name in enumerate(classes):
                writer.writerow([row["name"], name,
                                 round(per_class["precision"][i], 4),
                                 round(per_class["recall"][i], 4),
                                 round(per_class["f1"][i], 4)])


def plot_tradeoffs(rows, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for cost_key, flag_key, label, filename in [
        ("macs_m", "pareto_macs", "MACs per image (millions, log scale)", "accuracy_vs_macs.png"),
        ("weight_kb", "pareto_size", "Deployable weight size (KB, log scale)",
         "accuracy_vs_size.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for row in rows:
            marker = "s" if "INT8" in row["name"] else "o"
            ax.scatter(row[cost_key], row["accuracy"] * 100, marker=marker, s=60)
            ax.annotate(row["name"], (row[cost_key], row["accuracy"] * 100),
                        textcoords="offset points", xytext=(6, 4), fontsize=8)
        front = sorted((r for r in rows if r[flag_key]), key=lambda r: r[cost_key])
        if len(front) > 1:
            ax.plot([r[cost_key] for r in front], [r["accuracy"] * 100 for r in front],
                    linestyle="--", linewidth=1, label="Pareto front")
            ax.legend(loc="lower right")
        ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel("Test accuracy (%)")
        ax.set_title("Accuracy vs efficiency")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=200)
        plt.close(fig)


def relative_rows(rows):
    """Every model compared with the original (first row)."""
    base = rows[0]
    return [{
        "name": row["name"],
        "accuracy_change_points": (row["accuracy"] - base["accuracy"]) * 100,
        "smaller_by": base["weight_kb"] / row["weight_kb"],
        "fewer_calculations": base["macs_m"] / row["macs_m"],
        "less_activation_memory": base["peak_activation_kb"] / row["peak_activation_kb"],
    } for row in rows]


def times(value):
    return f"{value:.0f}×" if value >= 10 else f"{value:.1f}×"


def save_relative_table(rows, path):
    """Option 1: plain table, every number relative to the original."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "accuracy change (points)", "smaller by",
                         "fewer calculations", "less activation memory"])
        for rel in relative_rows(rows):
            writer.writerow([rel["name"], f"{rel['accuracy_change_points']:+.1f}",
                             times(rel["smaller_by"]), times(rel["fewer_calculations"]),
                             times(rel["less_activation_memory"])])


def plot_relative_table(rows, path, colored):
    """Option 1 (plain) or Option 2 (colour-coded) as an image for slides."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rel = relative_rows(rows)
    keys = ["accuracy_change_points", "smaller_by", "fewer_calculations",
            "less_activation_memory"]
    headers = ["Accuracy change\n(points)", "Smaller by", "Fewer\ncalculations",
               "Less activation\nmemory"]
    text = [[f"{r['accuracy_change_points']:+.1f}", times(r["smaller_by"]),
             times(r["fewer_calculations"]), times(r["less_activation_memory"])]
            for r in rel]

    # Score each cell 0 (worst) .. 1 (best) within its column.
    worst_drop = max(1e-9, max(-r["accuracy_change_points"] for r in rel))
    max_gain = {k: max(r[k] for r in rel) for k in keys[1:]}
    def score(r, key):
        if key == "accuracy_change_points":
            return 1 - (-r[key]) / worst_drop
        return math.log(r[key]) / math.log(max_gain[key]) if max_gain[key] > 1 else 1.0

    cmap = plt.get_cmap("RdYlGn")
    fig, ax = plt.subplots(figsize=(9, 1.6 + 0.55 * len(rel)))
    ax.axis("off")
    table = ax.table(cellText=text, rowLabels=[r["name"] for r in rel],
                     colLabels=headers, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.1)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white" if colored else "#cccccc")
        if r == 0:
            cell.set_facecolor("#333333")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
            cell.set_height(cell.get_height() * 1.3)
        elif c == -1:
            cell.set_facecolor("#eeeeee")
        elif colored:
            cell.set_facecolor(cmap(0.15 + 0.7 * score(rel[r - 1], keys[c])))
        else:
            cell.set_facecolor("white")
    ax.set_title("Compressed models compared with the original", fontsize=13, pad=12)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_bars(rows, path):
    """Option 3: accuracy, size and MACs as side-by-side bar charts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = {"original": "#7f7f7f", "fp32": "#1f77b4", "int8": "#ff7f0e"}
    bar_colors = [colors["original"] if i == 0 else colors[row["kind"]]
                  for i, row in enumerate(rows)]
    def short(row):
        if row["width"] == 1.0:
            return "Original"
        return f"w={row['width']:g}\n{row['kind'].upper()}"
    labels = [short(row) for row in rows]
    lowest = min(row["accuracy"] * 100 for row in rows)
    floor = max(0, 5 * math.floor((lowest - 3) / 5))

    panels = [
        ([row["accuracy"] * 100 for row in rows], f"Test accuracy (%) — axis starts at {floor}",
         "{:.1f}"),
        ([row["weight_kb"] / 1024 for row in rows], "Weight size (MB)", "{:.2f}"),
        ([row["macs_m"] for row in rows], "MACs per image (millions)", "{:.0f}"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(4.4 * 3, 4.4))
    for ax, (values, title, fmt) in zip(axes, panels):
        bars = ax.bar(range(len(rows)), values, color=bar_colors)
        ax.set_xticks(range(len(rows)), labels, fontsize=9)
        ax.set_title(title, fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), fmt.format(value),
                    ha="center", va="bottom", fontsize=9)
    axes[0].set_ylim(floor, 100)
    fig.legend(handles=[Patch(color=colors["original"], label="Original"),
                        Patch(color=colors["fp32"], label="FP32 student"),
                        Patch(color=colors["int8"], label="INT8 student")],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_headlines(rows, path):
    """Option 4: one plain sentence per compressed model, for slide headlines."""
    lines = []
    for rel in relative_rows(rows)[1:]:
        drop = -rel["accuracy_change_points"]
        per_point = rel["smaller_by"] / drop if drop > 0 else float("inf")
        lines.append(
            f"{rel['name']}: we give up {drop:.1f} accuracy points and get a model that is "
            f"{times(rel['smaller_by'])} smaller and needs {times(rel['fewer_calculations'])} "
            f"fewer calculations (about {per_point:.0f}× smaller per accuracy point lost)."
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_confusion(row, classes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = torch.tensor(row["confusion_matrix"], dtype=torch.float)
    normalized = matrix / matrix.sum(dim=1, keepdim=True).clamp(min=1)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            value = int(matrix[i, j])
            if value:
                ax.text(j, i, value, ha="center", va="center", fontsize=7,
                        color="white" if normalized[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(row["name"])
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-dir", type=Path, default=COMPRESSION_DIR / "results")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "models" / CHECKPOINT_NAME)
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "code" / "evaluation" / "results")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--skip-accuracy", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(0)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    entries, checkpoint = discover_models(args.models_dir, args.checkpoint)
    image_size = checkpoint["dataset"]["image_size"]
    classes = list(checkpoint["dataset"]["classes"])
    print(f"Found {len(entries)} models | input {image_size}x{image_size} | device {device}")

    test_loader = None
    if not args.skip_accuracy:
        import os
        os.chdir(PROJECT_ROOT)  # the loader expects the checkpoint in the working folder
        import load_eurosat_dense_checkpoint as dense
        # Own loader with num_workers=0: background workers can freeze on macOS.
        from torch.utils.data import DataLoader
        test_loader = DataLoader(dense.test_loader.dataset, batch_size=dense.BATCH_SIZE,
                                 shuffle=False, num_workers=0)

    rows = []
    for entry in entries:
        name, kind = entry["name"], entry["kind"]
        # Structure-based counting runs on CPU. The FP32 twin may still be on
        # the GPU from its own latency/accuracy run, so move it back first.
        reference = entry["reference"].cpu()
        print(f"\n--- {name} ---")
        bytes_per_value = INT8_BYTES if kind == "int8" else FP32_BYTES
        # Quantized models run on CPU (the INT8 operators are CPU-only here).
        run_device = torch.device("cpu") if kind == "int8" else device

        macs = count_macs(reference, image_size)
        row = {
            "name": name,
            "kind": kind,
            "width": entry["width"],
            "parameters": count_parameters(reference),
            "weight_kb": deployable_weight_bytes(reference, bytes_per_value) / 1024,
            "file_kb": entry["file"].stat().st_size / 1024,
            "macs_m": macs / 1e6,
            "ops_m": 2 * macs / 1e6,
            "peak_activation_kb": peak_activation_elements(reference, image_size)
                                  * bytes_per_value / 1024,
            "latency_device": str(run_device),
        }
        row["latency_ms"] = measure_latency(entry["model"], image_size, run_device,
                                            args.runs, args.warmup)
        if kind == "fp32" and run_device.type != "cpu":
            row["latency_cpu_ms"] = measure_latency(entry["model"], image_size,
                                                    torch.device("cpu"), args.runs, args.warmup)

        if test_loader is not None:
            labels, preds = predict(entry["model"], test_loader, run_device)
            row.update(quality_metrics(labels, preds, len(classes)))
        else:
            row.update({"accuracy": float("nan"), "macro_f1": float("nan"),
                        "macro_precision": float("nan"), "macro_recall": float("nan")})

        for key in ("accuracy", "macro_f1", "weight_kb", "macs_m", "latency_ms",
                    "peak_activation_kb"):
            print(f"  {key:20s} {row[key]:.4f}")
        rows.append(row)

    if test_loader is not None:
        for flag, row in zip(pareto_flags(rows, "macs_m"), rows):
            row["pareto_macs"] = flag
        for flag, row in zip(pareto_flags(rows, "weight_kb"), rows):
            row["pareto_size"] = flag

    save_table(rows, args.output_dir / "comparison_table.csv")
    (args.output_dir / "results.json").write_text(
        json.dumps({"image_size": image_size, "classes": classes, "models": rows}, indent=2),
        encoding="utf-8")

    if test_loader is not None:
        save_per_class(rows, classes, args.output_dir / "per_class_metrics.csv")
        plot_tradeoffs(rows, args.output_dir)
        # Presentation options for the team to choose from
        save_relative_table(rows, args.output_dir / "option1_relative_table.csv")
        plot_relative_table(rows, args.output_dir / "option1_relative_table.png", colored=False)
        plot_relative_table(rows, args.output_dir / "option2_colored_table.png", colored=True)
        plot_bars(rows, args.output_dir / "option3_bars.png")
        save_headlines(rows, args.output_dir / "option4_headlines.txt")
        for row in rows:
            safe = re.sub(r"[^A-Za-z0-9]+", "_", row["name"]).strip("_")
            plot_confusion(row, classes, args.output_dir / f"confusion_{safe}.png")

    print(f"\nResults saved in {args.output_dir}")


if __name__ == "__main__":
    main()