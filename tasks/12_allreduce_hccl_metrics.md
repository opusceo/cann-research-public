# Task 12: Distributed Metric Aggregation over HCCL on Ascend NPU

Implement a Python module with `allreduce_mean(value: float, device: torch.device) -> float` for aggregating scalar training metrics across Ascend NPU ranks (`torch_npu 2.7.1`).

Requirements:
- Import `torch`, `torch.distributed as dist`, and `torch_npu`.
- Create a `torch.float32` tensor on `device`, and if `dist.is_available()` and `dist.is_initialized()`, run `dist.all_reduce(tensor, op=dist.ReduceOp.SUM)` and divide by `dist.get_world_size()`.
- Return `float(tensor.item())`.
- Contain zero `torch.cuda`, `.cuda()`, `"cuda"`, or `nccl` references.
- Include type annotations and concise docstrings.
