# Efficient Aerial Land-Use Classification

## Model Compression

### Objective

This experiment compresses the supplied EuroSAT ResNet-18 while measuring the trade-off between predictive accuracy, model size, and computation. The dense checkpoint is kept unchanged as both the teacher and the baseline. The script trains smaller student models and then produces a static int8 version of each student.

**Pipeline:** dense ResNet-18 teacher → narrower students trained by knowledge distillation → best student selected using validation accuracy → static int8 quantization calibrated on validation images → teacher, FP32 students, and int8 students evaluated on the test split.

### Input resolution

The supplied checkpoint specifies 224 × 224 inputs, and the loader resizes EuroSAT's 64 × 64 images to that size. This experiment retains 224 × 224 so the teacher and compressed models use the checkpoint's expected preprocessing and their accuracy comparisons remain meaningful. Upscaling adds no image detail: for the same network, 224 × 224 requires approximately \((224/64)^2 = 12.25\) times as much spatial convolution work as 64 × 64. The reported MACs therefore describe the checkpoint's 224 × 224 setting; a 64 × 64 deployment should be evaluated as a separate experiment, including re-evaluation or retraining at that resolution.

The pipeline combines two compression steps:

1. **Knowledge distillation with narrower students** reduces the number of channels in the ResNet-18 stages, lowering parameter count and convolution computation. The teacher's output probabilities also provide a learning signal in addition to the ground-truth labels.
2. **Post-training static int8 quantization (PTQ)** quantizes the trained student using activation ranges measured on validation images. This reduces numerical precision and can reduce storage and inference cost on compatible hardware.

### Why these techniques?

Channel width reduction gives a smaller *dense* network. This is a practical choice for edge hardware because ordinary dense convolution kernels can use the smaller channel dimensions directly. By comparison, unstructured pruning can leave the model's dense tensor shapes and computation unchanged unless sparse storage and sparse kernels are supported; structured pruning also requires care to keep the ResNet residual branches compatible.

Shrinking a network can reduce accuracy, so the student is trained with **knowledge distillation**: it learns from both the labels and the provided high-performing teacher. The teacher's softer class probabilities can convey similarities between classes that a hard label alone does not provide.

Static int8 quantization is added after student training because it does not require retraining the teacher or running quantization-aware training. It calibrates activation ranges from representative, normalized validation images. This makes the procedure relatively simple to reproduce and lets the FP32 and int8 versions of each student be compared directly. Its practical benefit depends on the target runtime and hardware supporting the quantized operators; model-file size alone is not proof of lower latency or memory use.

By default, the script selects TorchAO's **ARM Inductor** quantizer on ARM64 hosts and **X86 Inductor** elsewhere. If the deployment target differs from the training host, set `--quantization-backend arm` or `--quantization-backend x86` explicitly. This matters for cross-platform work such as training on a Windows x86 machine for a Raspberry Pi 5. The script evaluates the exported graph eagerly and does not compile it with Inductor, so these accuracy runs do not establish which backend is faster. To measure deployment speed, use a compatible compiled/runtime path on the actual device and benchmark it there.

### Compression procedure

1. **Load the teacher and fixed EuroSAT splits.** The supplied `load_eurosat_dense_checkpoint.py` reconstructs the ResNet-18 from the checkpoint and provides the train, validation, and test loaders. Training images receive random horizontal/vertical flips and a 15-degree rotation; validation and test images use deterministic resizing and normalization.
2. **Train multiple student widths.** The script preserves the ResNet-18 residual-block layout and scales the stage channel counts (64, 128, 256, 512) by each requested width. The default widths 0.75, 0.5, 0.25, and 0.125 produce channels [48, 96, 192, 384], [32, 64, 128, 256], [16, 32, 64, 128], and [8, 16, 32, 64], respectively. Students start with a fresh initialization; the dense teacher provides the distillation targets.
3. **Optimize a combined loss.** For student logits \(z_s\), teacher logits \(z_t\), temperature \(T\), and soft-target weight \(\alpha\), training uses

   \[
   L = \alpha T^2\,\mathrm{KL}\bigl(
       \mathrm{softmax}(z_t/T)\,\|\,\mathrm{softmax}(z_s/T)
   \bigr)
       + (1-\alpha)\,\mathrm{CE}(z_s, y).
   \]

   The KL term transfers teacher predictions; cross-entropy keeps the student grounded in the dataset labels. The \(T^2\) factor follows the usual distillation scaling for softened probabilities.
4. **Select by validation accuracy.** The best FP32 student checkpoint across the requested training epochs is retained. The test set is not used to choose the epoch or calibrate quantization.
5. **Calibrate and quantize each student.** TorchAO PT2E prepares the model, observes validation-set activations, and converts it to a static int8 exported program. By default, calibration uses the full validation set.
6. **Evaluate and report.** The dense teacher and each FP32/int8 student are evaluated on the fixed test set. `metrics.json` records accuracy and compression measurements so accuracy loss can be compared with the reductions in model complexity and storage.

### Reproduce the experiment

Run commands from this project directory. Put `eurosat_resnet18_dense_student_checkpoint.pt` beside the scripts. Install a PyTorch/torchvision combination compatible with the machine, then install the TorchAO version used by this experiment:

```powershell
python -m pip install -r requirements.txt
python train_distilled_students.py --epochs 15 --widths 0.75 0.5 0.25 0.125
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
| `--output-dir` | `compression_results` | Folder for student artifacts and metrics. |

For example, to use the standard width sweep with a shorter calibration run:

```powershell
python train_distilled_students.py --epochs 20 --widths 0.75 0.5 0.25 0.125 --temperature 4 --alpha 0.5 --seed 42 --calibration-batches 16
```

The data loader uses batch size 64 with two workers. Its train/validation/test indices and class ordering come from the supplied checkpoint. For a strict reproducibility report, record the PyTorch, torchvision, TorchAO, and hardware versions used in addition to the command-line arguments.

For an ARM CPU quantization run, select the ARM backend explicitly:

```powershell
python train_distilled_students.py --epochs 15 --widths 0.75 0.5 0.25 0.125 --quantization-backend arm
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

No experiment results are pre-filled here: the full training command must run to produce real EuroSAT accuracy and compression measurements. For deployment claims, benchmark the selected artifact on the target device, including inference latency and peak memory. If PTQ causes an unacceptable accuracy drop, consider quantization-aware training as a follow-up experiment.