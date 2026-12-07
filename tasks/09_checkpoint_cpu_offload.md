# Task 09: Safe Checkpoint Save and Load for Ascend NPU

Implement a Python module with `save_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, step: int) -> None` and `load_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer | None = None, device: str = "npu:0") -> int` for `torch_npu 2.7.1`.

Requirements:
- Import `Path` from `pathlib`, `torch`, and `torch_npu`.
- Save state dicts cleanly and load with `map_location="cpu"` before moving the model to `target_device` (`device` if `torch.npu.is_available()` else `"cpu"`).
- Return the saved `step` integer from `load_checkpoint`.
- Contain zero `torch.cuda`, `.cuda()`, or `"cuda"` references.
- Include type annotations and concise docstrings.
