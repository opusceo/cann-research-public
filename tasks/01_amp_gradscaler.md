# Task 01: Migrate AMP (`autocast` + `GradScaler`) from CUDA to Ascend NPU

Implement a Python module with a function `create_amp_components(dtype=torch.float16)` and `train_step(model, optimizer, scaler, x, target, loss_fn)` migrated from `torch.cuda.amp` to `torch_npu` (CANN 9.0 / `torch_npu 2.7.1`).

Requirements:
- Import `torch` and `torch_npu`.
- Use NPU device (`"npu:0"` or `torch.npu.current_device()`) and `torch.npu.amp` / `torch.amp.autocast("npu", ...)` without any `torch.cuda`, `.cuda()`, or `"cuda"` references.
- Return `(scaler, autocast_ctx)` from `create_amp_components`, and return the scalar loss float from `train_step`.
- Include type annotations and concise docstrings.
