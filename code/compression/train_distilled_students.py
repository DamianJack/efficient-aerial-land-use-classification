"""Train distilled EuroSAT students, then apply static int8 quantization."""

import argparse
import copy
import json
import platform
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, in_channels, channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride, bias=False),
                nn.BatchNorm2d(channels),
            )
            if stride != 1 or in_channels != channels
            else nn.Identity()
        )
        self.relu1 = nn.ReLU(inplace=False)
        self.relu2 = nn.ReLU(inplace=False)

    def forward(self, x):
        residual = self.skip(x)
        x = self.relu1(self.bn1(self.conv1(x)))
        return self.relu2(self.bn2(self.conv2(x)) + residual)


class StudentResNet18(nn.Module):
    def __init__(self, num_classes, width):
        super().__init__()
        c1, c2, c3, c4 = [max(1, int(c * width)) for c in (64, 128, 256, 512)]
        self.in_channels = c1
        self.conv1 = nn.Conv2d(3, c1, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(c1)
        self.relu = nn.ReLU(inplace=False)
        self.pool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._layer(c1, 1)
        self.layer2 = self._layer(c2, 2)
        self.layer3 = self._layer(c3, 2)
        self.layer4 = self._layer(c4, 2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c4, num_classes)

        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(layer, nn.BatchNorm2d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)

    def _layer(self, channels, stride):
        blocks = [
            BasicBlock(self.in_channels, channels, stride),
            BasicBlock(channels, channels),
        ]
        self.in_channels = channels
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.fc(torch.flatten(self.avgpool(x), 1))


def evaluate(model, loader, device, set_eval=True):
    if set_eval:
        model.eval()
    correct = total = 0
    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(dim=1)
            correct += (predictions == labels.to(device)).sum().item()
            total += labels.numel()
    if not total:
        raise RuntimeError("Evaluation loader is empty.")
    return correct / total


def train_epoch(student, teacher, loader, optimizer, device, temperature, alpha):
    student.train()
    teacher.eval()
    batches = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        student_logits = student(images)
        with torch.no_grad():
            teacher_logits = teacher(images)
        soft_loss = F.kl_div(
            F.log_softmax(student_logits / temperature, dim=1),
            F.softmax(teacher_logits / temperature, dim=1),
            reduction="batchmean",
        ) * temperature**2
        loss = alpha * soft_loss + (1 - alpha) * F.cross_entropy(student_logits, labels)
        loss.backward()
        optimizer.step()
        batches += 1

    if not batches:
        raise RuntimeError("Training loader is empty.")


def distill(width, args, teacher, train_loader, val_loader, num_classes, device):
    torch.manual_seed(args.seed)
    student = StudentResNet18(num_classes, width).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.learning_rate)
    best_accuracy = -1.0
    best_weights = copy.deepcopy(student.state_dict())

    for epoch in range(1, args.epochs + 1):
        train_epoch(
            student, teacher, train_loader, optimizer, device,
            args.temperature, args.alpha,
        )
        val_accuracy = evaluate(student, val_loader, device)
        print(f"width={width:g} epoch={epoch}/{args.epochs} val_accuracy={val_accuracy:.4%}")
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_weights = copy.deepcopy(student.state_dict())

    student.load_state_dict(best_weights)
    return student.eval(), best_accuracy


def quantize_static(model, loader, image_size, batches, max_batch_size, backend):
    from torchao.quantization.pt2e import move_exported_model_to_eval
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    sample = torch.zeros(2, 3, image_size, image_size)
    batch_dim = torch.export.Dim("batch", min=1, max=max_batch_size)
    exported = torch.export.export(
        copy.deepcopy(model).cpu().eval(),
        (sample,),
        dynamic_shapes=({0: batch_dim},),
    ).module()
    move_exported_model_to_eval(exported)
    if backend == "arm":
        from torchao.quantization.pt2e.quantizer.arm_inductor_quantizer import (
            ArmInductorQuantizer,
            get_default_arm_inductor_quantization_config,
        )

        quantizer = ArmInductorQuantizer()
        quantizer.set_global(get_default_arm_inductor_quantization_config())
    else:
        from torchao.quantization.pt2e.quantizer.x86_inductor_quantizer import (
            X86InductorQuantizer,
            get_default_x86_inductor_quantization_config,
        )

        quantizer = X86InductorQuantizer()
        quantizer.set_global(get_default_x86_inductor_quantization_config())
    prepared = prepare_pt2e(exported, quantizer)
    calibrated_images = 0
    with torch.inference_mode():
        for index, (images, _) in enumerate(loader):
            if batches and index >= batches:
                break
            prepared(images)
            calibrated_images += images.size(0)
    if not calibrated_images:
        raise RuntimeError("The validation loader provided no calibration images.")
    quantized = convert_pt2e(prepared)
    used_attributes = {
        node.target for node in quantized.graph.nodes if node.op == "get_attr"
    }
    # PT2E retains original float parameters that the converted graph no longer reads.
    for name, _ in list(quantized.named_parameters()):
        if name.endswith(".weight") and name not in used_attributes:
            module_name, _, parameter_name = name.rpartition(".")
            delattr(quantized.get_submodule(module_name), parameter_name)
    return quantized, calibrated_images


def tensor_bytes(model):
    return sum(
        value.numel() * value.element_size()
        for value in model.state_dict().values()
        if isinstance(value, torch.Tensor)
    )


def weight_bytes(model):
    return sum(
        layer.weight.numel() * layer.weight.element_size()
        for layer in model.modules()
        if isinstance(layer, (nn.Conv2d, nn.Linear))
    )


def int8_weight_bytes(model):
    weights = [
        value
        for value in model.state_dict().values()
        if isinstance(value, torch.Tensor) and value.dtype == torch.int8
    ]
    if not weights:
        raise RuntimeError("The converted model contains no int8 weight tensors.")
    return sum(value.numel() * value.element_size() for value in weights)


def resolve_quantization_backend(requested):
    if requested != "auto":
        return requested
    machine = platform.machine().lower()
    return "arm" if machine.startswith("arm") or machine == "aarch64" else "x86"


def macs_per_image(model, image_size):
    macs = 0
    hooks = []

    def count(layer, _, output):
        nonlocal macs
        if isinstance(layer, nn.Conv2d):
            macs += (
                output.numel() * layer.in_channels * layer.kernel_size[0]
                * layer.kernel_size[1] // layer.groups
            )
        elif isinstance(layer, nn.Linear):
            macs += layer.in_features * layer.out_features

    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            hooks.append(layer.register_forward_hook(count))
    try:
        sample = torch.zeros(
            1, 3, image_size, image_size, device=next(model.parameters()).device
        )
        with torch.inference_mode():
            model.eval()(sample)
    finally:
        for hook in hooks:
            hook.remove()
    return macs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--widths", nargs="+", type=float, default=[0.75, 0.5, 0.25, 0.125]
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--quantization-backend",
        choices=("auto", "x86", "arm"),
        default="auto",
        help="Quantizer target; auto uses the current CPU architecture.",
    )
    parser.add_argument(
        "--calibration-batches",
        type=int,
        default=0,
        help="Calibration batches; 0 uses the full validation set.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()

    if args.epochs < 1 or args.calibration_batches < 0:
        parser.error("--epochs must be positive and --calibration-batches non-negative.")
    if args.learning_rate <= 0 or args.temperature <= 0 or not 0 <= args.alpha <= 1:
        parser.error("Use positive learning rate/temperature and --alpha in [0, 1].")
    if any(width <= 0 or width > 1 for width in args.widths):
        parser.error("Each --widths value must be in (0, 1].")

    import load_eurosat_dense_checkpoint as dense

    backend = resolve_quantization_backend(args.quantization_backend)
    teacher, device = dense.model.eval(), dense.DEVICE
    image_size = dense.image_size
    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline = {
        "test_accuracy": evaluate(teacher, dense.test_loader, device),
        "parameters": sum(p.numel() for p in teacher.parameters()),
        "weight_bytes": weight_bytes(teacher),
        "tensor_bytes": tensor_bytes(teacher),
        "macs_per_image": macs_per_image(teacher, image_size),
    }
    results = {"baseline": baseline, "students": []}

    for width in args.widths:
        student, best_val_accuracy = distill(
            width, args, teacher, dense.train_loader, dense.val_loader,
            len(dense.classes), device,
        )
        student = student.cpu().eval()
        fp32_path = args.output_dir / f"student_width_{width:g}_fp32.pt"
        torch.save(
            {
                "architecture": "student_resnet18",
                "width": width,
                "classes": dense.classes,
                "state_dict": student.state_dict(),
            },
            fp32_path,
        )

        fp32_accuracy = evaluate(student, dense.test_loader, "cpu")
        student_parameters = sum(p.numel() for p in student.parameters())
        fp32_macs = macs_per_image(student, image_size)
        fp32_weight_bytes = weight_bytes(student)
        fp32_tensor_bytes = tensor_bytes(student)
        quantized, calibration_images = quantize_static(
            student,
            dense.val_loader,
            image_size,
            args.calibration_batches,
            dense.BATCH_SIZE,
            backend,
        )
        quantized_weights_bytes = int8_weight_bytes(quantized)
        int8_val_accuracy = evaluate(
            quantized, dense.val_loader, "cpu", set_eval=False
        )
        int8_path = args.output_dir / f"student_width_{width:g}_int8.pt2"
        sample = torch.zeros(2, 3, image_size, image_size)
        batch_dim = torch.export.Dim("batch", min=1, max=dense.BATCH_SIZE)
        quantized_program = torch.export.export(
            quantized,
            (sample,),
            dynamic_shapes=({0: batch_dim},),
        )
        torch.export.save(quantized_program, str(int8_path))
        int8_model = torch.export.load(str(int8_path)).module()
        int8_accuracy = evaluate(int8_model, dense.test_loader, "cpu", set_eval=False)

        results["students"].append({
            "width": width,
            "best_validation_accuracy": best_val_accuracy,
            "fp32": {
                "test_accuracy": fp32_accuracy,
                "accuracy_change_percentage_points": (
                    fp32_accuracy - baseline["test_accuracy"]
                ) * 100,
                "parameters": student_parameters,
                "weight_bytes": fp32_weight_bytes,
                "tensor_bytes": fp32_tensor_bytes,
                "checkpoint_bytes": fp32_path.stat().st_size,
                "macs_per_image": fp32_macs,
                "parameter_reduction_percent": (
                    1 - student_parameters / baseline["parameters"]
                ) * 100,
                "mac_reduction_percent": (
                    1 - fp32_macs / baseline["macs_per_image"]
                ) * 100,
            },
            "int8": {
                "validation_accuracy": int8_val_accuracy,
                "test_accuracy": int8_accuracy,
                "calibration_images": calibration_images,
                "quantized_weight_bytes": quantized_weights_bytes,
                "model_state_tensor_bytes": tensor_bytes(quantized),
                "exported_program_bytes": int8_path.stat().st_size,
                "accuracy_change_percentage_points": (
                    int8_accuracy - baseline["test_accuracy"]
                ) * 100,
                "weight_size_reduction_vs_fp32_percent": (
                    1 - quantized_weights_bytes / fp32_weight_bytes
                ) * 100,
            },
        })
        print(f"width={width:g}: FP32={fp32_accuracy:.4%}, int8={int8_accuracy:.4%}")

    results["experiment"] = {
        "input_size": image_size,
        "classes": dense.classes,
        "split_seed": dense.checkpoint["split"]["seed"],
        "batch_size": dense.BATCH_SIZE,
        "num_workers": dense.NUM_WORKERS,
        "widths": args.widths,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "temperature": args.temperature,
        "alpha": args.alpha,
        "seed": args.seed,
        "quantization": "static int8; validation-set calibration",
        "calibration_batches": args.calibration_batches or "all",
        "backend": f"TorchAO {backend} InductorQuantizer",
    }
    report = args.output_dir / "metrics.json"
    report.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Results saved to {report.resolve()}")


if __name__ == "__main__":
    main()
