# Task 10: Ascend NPU Performance Profiling with `torch_npu.profiler`

Implement a Python module with `profile_npu_step(fn, out_dir: str, *args, **kwargs)` that captures one profiled execution trace using `torch_npu.profiler`.

Requirements:
- Import `torch` and `torch_npu`.
- Use `torch_npu.profiler.profile` with `ProfilerActivity.CPU` and `ProfilerActivity.NPU`, `on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(out_dir)`, and `prof.step()`.
- Synchronize NPU via `torch.npu.synchronize()` when available.
- Contain zero `torch.cuda`, `.cuda()`, or `"cuda"` references.
- Include type annotations and concise docstrings.
