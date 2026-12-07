# Task 05: Non-Blocking DataLoader Transfer to Ascend NPU

Implement a Python module with `build_npu_dataloader(dataset, batch_size: int, num_workers: int = 2)` and `transfer_batch(batch, device: torch.device)` migrated from CUDA to `torch_npu`.

Requirements:
- Import `torch`, `torch_npu`, and `torch.utils.data.DataLoader`.
- Configure `pin_memory=torch.npu.is_available()` and transfer tensors with `.to(device, non_blocking=True)`.
- Support tuple/list and dict batches cleanly.
- Contain zero `torch.cuda`, `.cuda()`, or `"cuda"` references.
- Include type annotations and concise docstrings.
