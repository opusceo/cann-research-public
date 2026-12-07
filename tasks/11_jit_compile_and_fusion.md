# Task 11: Inference Context Manager for Ascend NPU

Implement a Python module with `npu_inference_context(model: torch.nn.Module, dtype: torch.dtype = torch.float16)` as a `@contextmanager` that prepares a model for low-overhead NPU inference.

Requirements:
- Import `contextmanager` from `contextlib`, `torch`, and `torch_npu`.
- Switch model to `eval()`, disable JIT compilation via `torch.npu.set_compile_mode(jit_compile=False)` when NPU is available, and wrap execution in `torch.inference_mode()` + `torch.npu.amp.autocast(dtype=dtype)` (when NPU is available).
- Restore original `model.training` state on exit.
- Contain zero `torch.cuda`, `.cuda()`, or `"cuda"` references.
- Include type annotations and concise docstrings.
