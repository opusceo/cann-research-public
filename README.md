# CANN Research: CUDA → Ascend migration exercises

A collection of 12 small, independent PyTorch coding exercises for exploring migration from CUDA to Huawei Ascend NPUs. The tasks cover mixed precision, device fallback, stream timing, memory, checkpointing, profiling, and HCCL distributed training. These are engineering exercises, not a set of validated implementations or performance benchmarks.

## Run locally

Requires Python 3.9+ only; no package installation, network access, account, model weights, or NPU is required for this check.

```sh
python3 scripts/check_tasks.py
```

Start with [device selection and CPU fallback](tasks/04_device_selection_fallback.md), then pick another exercise from [tasks/](tasks/). The check validates the Markdown exercise collection only. It does not import PyTorch, run generated code, connect to a remote service, or verify correctness on hardware.

## Testing on hardware

The exercises refer to a target environment in the CANN 9.0 / torch_npu 2.7.1 family for context, not as a guaranteed compatibility matrix. Consult the vendor documentation for a compatible driver/runtime/PyTorch stack and validate implementation behavior on authorized hardware. Use only trusted checkpoints or a restricted tensor-only deserialization path; do not load untrusted serialized objects.

No cloud provisioning, deployment configuration, trained models, research inputs, or raw benchmark results are included. This is an independent research exercise collection, not an official Huawei product.
