# Task 03: Migrate CUDA Stream and Event Timing to Ascend NPU

Implement a Python module with `measure_npu_op(fn, *args, **kwargs) -> tuple[object, float]` that runs `fn(*args, **kwargs)` inside an NPU stream and measures elapsed milliseconds using NPU events.

Requirements:
- Import `torch` and `torch_npu`.
- Use `torch.npu.Stream()` and `torch.npu.Event(enable_timing=True)` (plus `synchronize()` and `elapsed_time()`).
- Contain zero `torch.cuda`, `.cuda()`, or `"cuda"` references.
- Include type annotations and concise docstrings.
