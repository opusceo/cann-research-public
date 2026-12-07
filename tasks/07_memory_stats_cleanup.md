# Task 07: NPU Memory Diagnostics and Cache Cleanup

Implement a Python module with `get_npu_memory_mb(device: int = 0) -> dict[str, float]` and `clear_npu_cache() -> None` for Ascend NPU (`torch_npu 2.7.1`).

Requirements:
- Import `torch` and `torch_npu`.
- Query `torch.npu.memory_allocated(device)` and `torch.npu.max_memory_allocated(device)` (converted to MB) when `torch.npu.is_available()` is True; return zeros when unavailable.
- Call `torch.npu.synchronize()` and `torch.npu.empty_cache()` in `clear_npu_cache()` when NPU is available.
- Contain zero `torch.cuda`, `.cuda()`, or `"cuda"` references.
- Include type annotations and concise docstrings.
