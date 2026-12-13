# Efficient Aerial Land-Use Classification

Computer Vision Portfolio 2, Assignment 2 (Prof. Dr. Dominik Seuß, THWS).

The provided ResNet-18 classifies EuroSAT aerial images into 10 land-use classes with 98.44 % test accuracy, but it was built without edge-deployment constraints. This project:

1. **Task 1 – Model compression:** trains smaller students by knowledge distillation and quantizes them to INT8 (`code/compression/`).
2. **Task 2 – Accuracy–efficiency trade-off:** compares every compressed model with the original on quality and efficiency (`code/evaluation/`).
3. **Task 3 – Edge hardware selection:** checks every model against the three candidate devices (`code/hardware/`).

## Key results

| Model | Test accuracy | Weights | MACs / image | Note |
|---|---:|---:|---:|---|
| ResNet-18 (original, FP32) | 98.44 % | 42.6 MB | 1,814 M | baseline |
| Student w = 0.75 (FP32 / INT8) | 95.28 / 95.19 % | 24.0 / 6.02 MB | 1,042 M | dominated by w = 0.5 |
| Student w = 0.5 (FP32 / INT8) | 96.02 / 96.02 % | 10.7 / 2.69 MB | 483 M | most accurate student |
| **Student w = 0.25 (FP32 / INT8)** | **95.73 / 95.65 %** | **2.68 / 0.68 MB** | **135 M** | **final candidate** |
| Student w = 0.125 (FP32 / INT8) | 92.79 / 92.69 % | 0.67 / 0.17 MB | 41 M | largest accuracy loss |

**Final choice:** Student w = 0.25 (FP32) on the **Raspberry Pi 5** — 95.7 % accuracy (−2.7 points), 16× smaller weights, 13× fewer operations, about 13.5 ms per image (≈ 74 FPS, limit 50 ms). See [Final model and device](#final-model-and-device).

## Repository structure

```
efficient-aerial-land-use-classification/
├── README.md
├── requirements.txt
├── data/                      # EuroSAT, downloaded automatically (not in Git)
├── models/
│   └── eurosat_resnet18_dense_student_checkpoint.pt   # provided original model
├── code/
│   ├── compression/           # Task 1
│   │   ├── load_eurosat_dense_checkpoint.py
│   │   ├── train_distilled_students.py
│   │   └── results/           # student models (FP32 .pt, INT8 .pt2) + metrics.json
│   ├── evaluation/            # Task 2
│   │   ├── evaluate_models.py
│   │   └── results/           # tables, charts, confusion matrices, results.json
│   └── hardware/              # Task 3
│       ├── check_hardware.py
│       └── results/           # hardware_fit.csv / .json / _table.png
└── report/                    # presentation slides (HTML) and contribution statement
```

## Setup

Tested with Python 3.11 on macOS (Apple Silicon).

```bash
conda create -n cv2 python=3.11 -y
conda activate cv2
pip install -r requirements.txt
```

The EuroSAT dataset (about 90 MB) is downloaded into `data/` on the first run.

## How to run

All commands are run from the project root, in this order:

```bash
# Task 1: train and quantize the students (long; results are already in the repo)
python code/compression/train_distilled_students.py

# Task 2: measure all models (about 10-15 min on a laptop)
python code/evaluation/evaluate_models.py

# Task 3: check every model against the three devices (about 1 s)
python code/hardware/check_hardware.py
```

Task 2 reads the models from `code/compression/results/`. Task 3 reads Task 2's `results.json`, so run Task 2 first. Neither Task 2 nor Task 3 trains anything, so repeated runs give the same numbers (only latency varies slightly).

---

## Task 1: Model compression

### Objective

This experiment compresses the supplied EuroSAT ResNet-18 while measuring the trade-off between predictive accuracy, model size, and computation. The dense checkpoint is kept unchanged as both the teacher and the baseline. The script trains smaller student models and then produces a static int8 version of each student.

**Pipeline:** dense ResNet-18 teacher → narrower students trained by knowledge distillation → best student selected using validation accuracy → static int8 quantization calibrated on validation images → teacher, FP32 students, and int8 students evaluated on the test split.

### Input resolution

The supplied checkpoint specifies 224 × 224 inputs, and the loader resizes EuroSAT's 64 × 64 images to that size. This experiment retains 224 × 224 so the teacher and compressed models use the checkpoint's expected preprocessing and their accuracy comparisons remain meaningful. Upscaling adds no image detail: for the same network, 224 × 224 requires approximately $(224/64)^2 = 12.25$ times as much spatial convolution work as 64 × 64. The reported MACs therefore describe the checkpoint's 224 × 224 setting; a 64 × 64 deployment should be evaluated as a separate experiment, including re-evaluation or retraining at that resolution.

The pipeline combines two compression steps:

1. **Knowledge distillation with narrower students** reduces the number of channels in the ResNet-18 stages, lowering parameter count and convolution computation. The teacher's output probabilities also provide a learning signal in addition to the ground-truth labels.
2. **Post-training static int8 quantization (PTQ)** quantizes the trained student using activation ranges measured on validation images. This reduces numerical precision and can reduce storage and inference cost on compatible hardware.

### Why these techniques?

Channel width reduction gives a smaller *dense* network. This is a practical choice for edge hardware because ordinary dense convolution kernels can use the smaller channel dimensions directly. By comparison, unstructured pruning can leave the model's dense tensor shapes and computation unchanged unless sparse storage and sparse kernels are supported; structured pruning also requires care to keep the ResNet residual branches compatible.

Shrinking a network can reduce accuracy, so the student is trained with **knowledge distillation**: it learns from both the labels and the provided high-performing teacher. The teacher's softer class probabilities can convey similarities between classes that a hard label alone does not provide.

Static int8 quantization is added after student training because it does not require retraining the teacher or running quantization-aware training. It calibrates activation ranges from representative, normalized validation images. This makes the procedure relatively simple to reproduce and lets the FP32 and int8 versions of each student be compared directly. Its practical benefit depends on the target runtime and hardware supporting the quantized operators; model-file size alone is not proof of lower latency or memory use.

By default, the script selects TorchAO's **ARM Inductor** quantizer on ARM64 hosts and **X86 Inductor** elsewhere. If the deployment target differs from the training host, set `--quantization-backend arm` or `--quantization-backend x86` explicitly. This matters for cross-platform work such as training on a Windows x86 machine for a Raspberry Pi 5. The script evaluates the exported graph eagerly and does not compile it with Inductor, so these accuracy runs do not establish which backend is faster. To measure deployment speed, use a compatible compiled/runtime path on the actual device and benchmark it there.

### Compression procedure

1. **Load the teacher and fixed EuroSAT splits.** The supplied `code/compression/load_eurosat_dense_checkpoint.py` reconstructs the ResNet-18 from the checkpoint and provides the train, validation, and test loaders. Training images receive random horizontal/vertical flips and a 15-degree rotation; validation and test images use deterministic resizing and normalization.
2. **Train multiple student widths.** The script preserves the ResNet-18 residual-block layout and scales the stage channel counts (64, 128, 256, 512) by each requested width. The default widths 0.75, 0.5, 0.25, and 0.125 produce channels [48, 96, 192, 384], [32, 64, 128, 256], [16, 32, 64, 128], and [8, 16, 32, 64], respectively. Students start with a fresh initialization; the dense teacher provides the distillation targets.
3. **Optimize a combined loss.** For student logits $z_s$, teacher logits $z_t$, temperature $T$, and soft-target weight $\alpha$, training uses

   $$
   L = \alpha T^2\,\mathrm{KL}\bigl(\mathrm{softmax}(z_t/T)\,\|\,\mathrm{softmax}(z_s/T)\bigr) + (1-\alpha)\,\mathrm{CE}(z_s, y)
   $$

   The KL term transfers teacher predictions; cross-entropy keeps the student grounded in the dataset labels. The $T^2$ factor follows the usual distillation scaling for softened probabilities.
4. **Select by validation accuracy.** The best FP32 student checkpoint across the requested training epochs is retained. The test set is not used to choose the epoch or calibrate quantization.
5. **Calibrate and quantize each student.** TorchAO PT2E prepares the model, observes validation-set activations, and converts it to a static int8 exported program. By default, calibration uses the full validation set.
6. **Evaluate and report.** The dense teacher and each FP32/int8 student are evaluated on the fixed test set. `metrics.json` records accuracy and compression measurements so accuracy loss can be compared with the reductions in model complexity and storage.

### Reproduce the experiment

Run commands from the project root. The checkpoint is read from `models/eurosat_resnet18_dense_student_checkpoint.pt`. Install a PyTorch/torchvision combination compatible with the machine, then install the TorchAO version used by this experiment:

```bash
python -m pip install -r requirements.txt
python code/compression/train_distilled_students.py --epochs 15 --widths 0.75 0.5 0.25 0.125
```

The EuroSAT dataset is downloaded by the loader if it is not already present. The loader uses the stored split indices and checkpoint preprocessing values. The default configurations and tunable parameters are:

| Parameter | Default | Description |
|---|---:|---|
| `--widths` | `0.75 0.5 0.25 0.125` | Channel multipliers for the student ResNet-18s. |
| `--epochs` | `15` | Maximum training epochs per student; best validation epoch is saved. |
| `--learning-rate` | `0.001` | AdamW learning rate. |
| `--temperature` | `4.0` | Softens teacher and student probabilities for distillation. |
| `--alpha` | `0.5` | Weight on distillation loss; the remaining weight is cross-entropy. |
| `--seed` | `42` | Initializes each student and supports repeatability. |
| `--quantization-backend` | `auto` | PT2E quantizer target: `auto`, `x86`, or `arm`. Auto-detects the host CPU; specify the target explicitly for cross-compilation/deployment. |
| `--calibration-batches` | `0` | `0` means all validation batches; a positive number limits calibration. |
| `--output-dir` | `code/compression/results` | Folder for student artifacts and metrics. |

For example, to use the standard width sweep with a shorter calibration run:

```bash
python code/compression/train_distilled_students.py --epochs 20 --widths 0.75 0.5 0.25 0.125 --temperature 4 --alpha 0.5 --seed 42 --calibration-batches 16
```

The data loader uses batch size 64 with two workers. Its train/validation/test indices and class ordering come from the supplied checkpoint. For a strict reproducibility report, record the PyTorch, torchvision, TorchAO, and hardware versions used in addition to the command-line arguments.

For an ARM CPU quantization run, select the ARM backend explicitly:

```bash
python code/compression/train_distilled_students.py --epochs 15 --widths 0.75 0.5 0.25 0.125 --quantization-backend arm
```

### Outputs and evaluation

For each width, the output directory contains:

- `student_width_<width>_fp32.pt`: the best validation-selected FP32 student state dictionary and class metadata.
- `student_width_<width>_int8.pt2`: the quantized PyTorch exported program.
- `metrics.json`: teacher baseline, student results, experiment settings, and compression measurements.

The `.pt2` artifact can be opened with `torch.export.load(path).module()` for inference in a compatible PyTorch runtime. Exported PT2E models do not use the ordinary `.train()` / `.eval()` interface. Before the second export, the script removes FP32 parameters that are not referenced by the converted graph; it retains quantized weights and required biases. The exported-program archive still includes an example input and graph metadata, so its file size is not the quantized weight size.

Interpret `metrics.json` as follows:

- **Test accuracy** measures predictive performance. The accuracy change is reported in percentage points relative to the teacher's test accuracy.
- **Parameters and MACs per image** are compared for the dense teacher and FP32 students. MACs count convolution and linear multiply-accumulate operations for the configured input size; they do not represent measured latency.
- **FP32 weight bytes** count convolution and linear weights; **tensor bytes** count all state-dictionary tensors. These differ because the latter includes biases and BatchNorm state.
- **Quantized weight bytes** count the int8 weight tensors only. The reported weight-size reduction compares this value with FP32 weight bytes; it is the useful comparison for weight compression and should be about 4× for int8 weights, with minor format/metadata differences excluded.
- **Model-state tensor bytes** include int8 weights plus quantization scales, zero points, and required biases. **Exported-program bytes** is the full `.pt2` archive size, including an example input and graph metadata; do not use it as the int8-weight size.
- **Backend choice** records whether the X86 or ARM Inductor quantizer produced the PT2E graph. It does not by itself guarantee speedup; backend lowering and runtime support must match the target CPU.
- **Int8 validation accuracy** helps reveal quantization degradation before the final int8 test-set accuracy is reported. Calibration images are counted in the report.

Compare all widths to identify the smallest model whose validation/test accuracy remains acceptable for the application. Then compare each FP32 student with its int8 version to isolate the additional effect of quantization. Use the teacher's measured test accuracy in the generated report as the baseline for comparisons on this exact split.

The results of the run used in this project are stored in `code/compression/results/metrics.json` and evaluated in Task 2. For deployment claims, benchmark the selected artifact on the target device, including inference latency and peak memory. If PTQ causes an unacceptable accuracy drop, consider quantization-aware training as a follow-up experiment.

---

## Task 2: Accuracy–efficiency trade-off

`code/evaluation/evaluate_models.py` evaluates the original ResNet-18 and every student found in `code/compression/results/` on the fixed test split (4,050 images).

### Measures and why they are used

| Measure | What it shows | Why |
|---|---|---|
| Test accuracy | Share of test images classified correctly | Main quality number; directly comparable to the original 98.44 % |
| Macro precision / recall / F1 | Average over the 10 classes, each class weighted equally | Reveals if one class degrades, which accuracy can hide |
| Per-class metrics + confusion matrix | Which classes get confused | Explains where accuracy is lost |
| Parameters | Number of weights | Model capacity |
| Deployable weight size | Bytes the device must store (BatchNorm folded; INT8 = 1 byte per weight plus per-channel scale and bias) | Compared with device storage |
| MACs per image (operations = 2 × MACs) | Compute work for one 224 × 224 image | Hardware-independent; compared with device compute budget |
| Latency (batch 1) | Median time per image on the development machine | Real-speed sanity check |
| Peak activation memory | Largest amount of intermediate data alive at once | Compared with device RAM |
| Pareto flag | Whether another model is both cheaper and more accurate | Identifies sensible candidates |

Notes:
- The `.pt2` file size is reported but not used for decisions, because it also contains graph metadata and an example input.
- FP32 latency is measured on the GPU (MPS/CUDA) when available and also on CPU (`latency_cpu_ms` in `results.json`); INT8 runs on CPU only. Compare CPU timings.
- INT8 can be slower than FP32 on the development Mac, because the exported graph runs eagerly without a compiled INT8 backend. INT8 speed on the target is therefore estimated in Task 3, not taken from these timings.

### Outputs (`code/evaluation/results/`)

- `comparison_table.csv`, `results.json`, `per_class_metrics.csv`
- `accuracy_vs_size.png`, `accuracy_vs_macs.png` (with Pareto front)
- `option1_relative_table.png/.csv`, `option2_colored_table.png`, `option3_bars.png`, `option4_headlines.txt` (presentation variants)
- `confusion_<model>.png` for every model

---

## Task 3: Edge hardware selection

`code/hardware/check_hardware.py` checks every model from Task 2 against the three devices from the assignment, using the five criteria it asks for:

1. **Storage:** deployable weight size vs. memory available for model weights
2. **Runtime memory:** weights (if RAM is shared) + peak activations + input image + runtime overhead vs. RAM
3. **Compute:** operations per image vs. the budget at 20 FPS (effective compute rate ÷ 20)
4. **Numerical precision:** model format (FP32/INT8) vs. device support from the table
5. **Inference performance:** estimated latency = operations per image ÷ effective compute rate, vs. ≤ 50 ms (batch 1)

Each check is PASS, CONDITIONAL (support is runtime-dependent) or FAIL.

### Assumptions

- Device values are the assignment's design values (not manufacturer peaks).
- 1 MAC = 2 operations; input is one 3 × 224 × 224 image per inference.
- Runtime overhead is not given in the table and is assumed: MAX78000 16 KB (firmware, buffers), Raspberry Pi 5 1 GB (OS + Python + PyTorch/ONNX Runtime), Jetson 2 GB (OS + CUDA/TensorRT).
- Latency is estimated from the compute budget, not measured on the device.

### Outputs (`code/hardware/results/`)

- `hardware_fit.csv`, `hardware_fit.json` (all checks plus the assumptions), `hardware_fit_table.png`

### Final model and device

**Decision: Student w = 0.25 (FP32) on the Raspberry Pi 5.**

| Check (Pi 5, w = 0.25 FP32) | Model needs | Device offers | Result |
|---|---|---|---|
| Storage | 2.68 MB weights | 8 GB | PASS |
| Runtime memory | ≈ 1.0 GB (incl. assumed 1 GB runtime) | 8 GB | PASS |
| Compute | 271 M operations / image | 1 G operations / image at 20 FPS | PASS (27 %) |
| Precision | FP32 | FP32 native on Cortex-A76 | PASS |
| Latency (batch 1) | ≈ 13.5 ms (271 M ÷ 20 GOPS) | ≤ 50 ms | PASS (≈ 74 FPS) |

**Sanity check from our own measurements:** on the development Mac CPU, w = 0.25 FP32 took about 3.2 ms per image (original: 9.7 ms), so an estimate of about 13.5 ms on the slower Raspberry Pi CPU is plausible.

**Why this model:** 95.7 % test accuracy (−2.7 points vs. the original), 16× smaller weights and 13× fewer operations. It is only 0.3 points below w = 0.5, while w = 0.5 would use 97 % of the Pi's compute budget (≈ 48 ms per image, almost no safety margin). w = 0.125 loses another 2.9 points (92.8 %), which is not needed on the Pi.

**Why not the MAX78000:** even the smallest student (w = 0.125 INT8, 177 KB weights, 82 M operations) needs about 408 KB of RAM for activations and the 224 × 224 input (the input alone is 147 KB) against 128 KB, and the table lists no INT8 or FP32 support on its CNN accelerator.

**Why not the Jetson Orin Nano:** every model fits, but w = 0.25 would use only 0.3 % of its compute budget, so it is oversized for a payload- and power-limited aircraft.

**Why FP32 and not INT8:** on the Pi the limiting resource is compute, not memory, and INT8 does not reduce the number of MACs. FP32 runs natively, whereas INT8 support on the Pi is runtime-dependent and the current INT8 files were quantized with the x86 backend. An ARM-quantized INT8 version (0.68 MB, 4× smaller) is an optional next step.

---

## Presentation

The slides are in `report/Efficient_aerial_land_use_classification.html`. Open the file in a browser: ← → to navigate, **N** for speaker notes, **F** for fullscreen.

## Contributions

| Member | Contribution |
|---|---|
| Krishna Kapoor | Task 1: knowledge distillation and INT8 quantization (`code/compression/`), Task 1 documentation |
| Shravani Joshi | Task 2: evaluation script and results (`code/evaluation/`); Task 3: hardware check and final device decision (`code/hardware/`); repository structure, README and slides |