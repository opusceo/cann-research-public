# Task 08: Reproducible Seeding and Compile Mode on Ascend NPU

Implement a Python module with `seed_npu_everything(seed: int = 42, jit_compile: bool = False) -> None` for deterministic runs on Ascend NPU (`torch_npu 2.7.1`).

Requirements:
- Import `random`, `torch`, and `torch_npu`.
- Set seeds with `random.seed(seed)`, `torch.manual_seed(seed)`, and when `torch.npu.is_available()` also `torch.npu.manual_seed(seed)` and `torch.npu.manual_seed_all(seed)`.
- Configure `torch.npu.set_compile_mode(jit_compile=jit_compile)` when NPU is available.
- Contain zero `torch.cuda`, `.cuda()`, or `"cuda"` references.
- Include type annotations and concise docstrings.
