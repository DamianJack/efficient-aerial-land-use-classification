"""Task 3: check every model against the three edge devices.

Reads the Task 2 results (no model is loaded, nothing is trained), so it runs
in a second and gives the same answer every time.

Run from the project root:

    python code/hardware/check_hardware.py

Optional:
    --results task2_evaluation/results/results.json
    --output-dir task3_hardware/results

For every model x device it checks the five points from the assignment:
    1. Storage      : do the weights fit into the memory for model weights?
    2. Runtime RAM  : weights + activations + input image + runtime overhead
    3. Compute      : operations per image vs the device budget at 20 FPS
    4. Precision    : does the device support the model's number format?
    5. Performance  : estimated time per image vs the 50 ms limit (batch 1)
"""

import argparse
import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_FPS = 20
MAX_LATENCY_MS = 1000 / REQUIRED_FPS          # 50 ms per image

KB = 1024
MB = 1024 * KB
GB = 1024 * MB

# --------------------------------------------------------------------------
# Device data, taken from the table in the assignment PDF.
# "runtime_overhead_bytes" is OUR ASSUMPTION (not in the table): memory the
# software stack itself needs before the model is even loaded.
# --------------------------------------------------------------------------
DEVICES = [
    {
        "name": "MAX78000FTHR",
        "class": "TinyML MCU + CNN accelerator",
        "weight_memory_bytes": 442 * KB,       # dedicated CNN weight memory
        "ram_bytes": 128 * KB,                 # general-purpose SRAM
        "ram_shared_with_weights": False,
        "runtime_overhead_bytes": 16 * KB,     # assumption: firmware, stack, buffers
        "effective_gops": 2,
        "precision": {"fp32": "no", "fp16": "no", "int8": "no"},
    },
    {
        "name": "Raspberry Pi 5 (8 GB)",
        "class": "Edge CPU",
        "weight_memory_bytes": 8 * GB,         # shared 8 GB RAM
        "ram_bytes": 8 * GB,
        "ram_shared_with_weights": True,
        "runtime_overhead_bytes": 1 * GB,      # assumption: OS + Python + PyTorch/ONNX Runtime
        "effective_gops": 20,
        "precision": {"fp32": "yes", "fp16": "runtime-dependent",
                      "int8": "runtime-dependent"},
    },
    {
        "name": "NVIDIA Jetson Orin Nano Super",
        "class": "Edge AI GPU",
        "weight_memory_bytes": 8 * GB,         # shared 8 GB RAM
        "ram_bytes": 8 * GB,
        "ram_shared_with_weights": True,
        "runtime_overhead_bytes": 2 * GB,      # assumption: OS + CUDA/TensorRT context
        "effective_gops": 2000,
        "precision": {"fp32": "yes", "fp16": "hardware accelerated",
                      "int8": "hardware accelerated"},
    },
]

BYTES_PER_VALUE = {"fp32": 4, "int8": 1}


def fmt_bytes(value):
    if value >= GB:
        return f"{value / GB:.2f} GB"
    if value >= MB:
        return f"{value / MB:.2f} MB"
    return f"{value / KB:.0f} KB"


def check(model, device, image_size):
    """Return the five checks for one model on one device."""
    kind = model["kind"]                                   # "fp32" or "int8"
    weight_bytes = model["weight_kb"] * KB
    activation_bytes = model["peak_activation_kb"] * KB
    input_bytes = 3 * image_size * image_size * BYTES_PER_VALUE[kind]
    ops_per_image = 2 * model["macs_m"] * 1e6              # 1 MAC = 2 operations

    # 1. Storage
    storage_use = weight_bytes / device["weight_memory_bytes"]
    storage_ok = storage_use <= 1

    # 2. Runtime RAM
    ram_needed = activation_bytes + input_bytes + device["runtime_overhead_bytes"]
    if device["ram_shared_with_weights"]:
        ram_needed += weight_bytes
    ram_use = ram_needed / device["ram_bytes"]
    ram_ok = ram_use <= 1

    # 3. Compute budget at 20 FPS
    budget_ops = device["effective_gops"] * 1e9 / REQUIRED_FPS
    compute_use = ops_per_image / budget_ops
    compute_ok = compute_use <= 1

    # 4. Numerical precision
    support = device["precision"][kind]
    precision_ok = support in ("yes", "hardware accelerated")
    precision_status = "PASS" if precision_ok else (
        "CONDITIONAL" if support == "runtime-dependent" else "FAIL")

    # 5. Estimated inference time (batch 1)
    latency_ms = ops_per_image / (device["effective_gops"] * 1e9) * 1000
    fps = 1000 / latency_ms
    latency_ok = latency_ms <= MAX_LATENCY_MS

    statuses = ["PASS" if storage_ok else "FAIL",
                "PASS" if ram_ok else "FAIL",
                "PASS" if compute_ok else "FAIL",
                precision_status,
                "PASS" if latency_ok else "FAIL"]
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "CONDITIONAL" in statuses:
        overall = "CONDITIONAL"
    else:
        overall = "PASS"

    return {
        "model": model["name"],
        "device": device["name"],
        "accuracy": model.get("accuracy"),
        "storage": f"{fmt_bytes(weight_bytes)} of {fmt_bytes(device['weight_memory_bytes'])} "
                   f"({storage_use:.1%})",
        "storage_status": statuses[0],
        "ram": f"{fmt_bytes(ram_needed)} of {fmt_bytes(device['ram_bytes'])} ({ram_use:.1%})",
        "ram_status": statuses[1],
        "compute": f"{ops_per_image / 1e6:.0f} MOP of {budget_ops / 1e6:.0f} MOP "
                   f"({compute_use:.1%})",
        "compute_status": statuses[2],
        "precision": f"{kind.upper()}: {support}",
        "precision_status": statuses[3],
        "latency": f"{latency_ms:.1f} ms ({fps:.0f} FPS)",
        "latency_status": statuses[4],
        "overall": overall,
        # raw numbers, for the report
        "weight_bytes": weight_bytes,
        "activation_bytes": activation_bytes,
        "input_bytes": input_bytes,
        "ram_needed_bytes": ram_needed,
        "ops_per_image": ops_per_image,
        "storage_use": storage_use,
        "ram_use": ram_use,
        "compute_use": compute_use,
        "estimated_latency_ms": latency_ms,
        "estimated_fps": fps,
    }


def plot_fit_table(results, models, path):
    """Green/amber/red grid: rows = models, columns = devices."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"PASS": "#4CAF50", "CONDITIONAL": "#FFC107", "FAIL": "#E57373"}
    device_names = [d["name"] for d in DEVICES]
    model_names = [m["name"] for m in models]
    lookup = {(r["model"], r["device"]): r for r in results}

    text = []
    for model in model_names:
        row = []
        for device in device_names:
            r = lookup[(model, device)]
            row.append(f"{r['overall']}\n{r['estimated_latency_ms']:.1f} ms | "
                       f"compute {r['compute_use']:.0%}")
        text.append(row)

    fig, ax = plt.subplots(figsize=(11, 1.6 + 0.75 * len(model_names)))
    ax.axis("off")
    table = ax.table(cellText=text, rowLabels=model_names, colLabels=device_names,
                     cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.6)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if r == 0:
            cell.set_facecolor("#333333")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        elif c == -1:
            cell.set_facecolor("#eeeeee")
        else:
            status = lookup[(model_names[r - 1], device_names[c])]["overall"]
            cell.set_facecolor(colors[status])
    ax.set_title("Which model fits which device? (PASS / CONDITIONAL / FAIL)",
                 fontsize=12, pad=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path,
                        default=PROJECT_ROOT / "code" / "evaluation" / "results" / "results.json")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "code" / "hardware" / "results")
    args = parser.parse_args()

    data = json.loads(args.results.read_text(encoding="utf-8"))
    models, image_size = data["models"], data["image_size"]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = [check(m, d, image_size) for m in models for d in DEVICES]

    # Console summary
    for device in DEVICES:
        print(f"\n=== {device['name']} ({device['class']}) ===")
        for r in (x for x in results if x["device"] == device["name"]):
            print(f"\n  {r['model']}  ->  {r['overall']}")
            for key in ("storage", "ram", "compute", "precision", "latency"):
                print(f"    {key:10s} {r[key + '_status']:12s} {r[key]}")

    # Files
    columns = ["model", "device", "accuracy", "storage", "storage_status", "ram",
               "ram_status", "compute", "compute_status", "precision",
               "precision_status", "latency", "latency_status", "overall"]
    with (args.output_dir / "hardware_fit.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    assumptions = {
        "required_fps": REQUIRED_FPS,
        "max_latency_ms": MAX_LATENCY_MS,
        "input_size": image_size,
        "one_mac_equals_operations": 2,
        "latency_estimate": "operations per image / effective compute rate (table value)",
        "runtime_overhead_assumed": {d["name"]: fmt_bytes(d["runtime_overhead_bytes"])
                                     for d in DEVICES},
        "notes": [
            "Weight size = deployable weights with BatchNorm folded (from Task 2).",
            "Activation memory = estimated peak of live activations (from Task 2).",
            "Input image counted once: 3 x H x W values.",
            "Runtime overhead is our assumption, not in the device table.",
            "Effective compute rates are the assignment's design values, not "
            "manufacturer peaks.",
        ],
    }
    (args.output_dir / "hardware_fit.json").write_text(
        json.dumps({"assumptions": assumptions, "results": results}, indent=2),
        encoding="utf-8")
    plot_fit_table(results, models, args.output_dir / "hardware_fit_table.png")
    print(f"\nResults saved in {args.output_dir}")


if __name__ == "__main__":
    main()
