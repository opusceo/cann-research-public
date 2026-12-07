# Task 04: Safe NPU Device Selection and Fallback

Implement a Python module with `get_target_device(preferred_index: int = 0) -> torch.device` and `move_to_device(obj, device: torch.device)` for Ascend NPU (`torch_npu 2.7.1`).

Requirements:
- Import `torch` and `torch_npu`.
- Use `torch.npu.is_available()` and `torch.npu.device_count()` to validate `preferred_index`, falling back to `torch.device("cpu")` when NPU is unavailable.
- Support moving tensors, `nn.Module` instances, and nested dicts/lists/tuples of tensors in `move_to_device`.
- Contain zero `torch.cuda`, `.cuda()`, or `"cuda"` references.
- Include type annotations and concise docstrings.
