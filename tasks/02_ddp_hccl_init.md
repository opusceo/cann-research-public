# Task 02: Migrate DistributedDataParallel (`nccl` -> `hccl`) to Ascend NPU

Implement a Python module with `init_npu_distributed(local_rank: int, world_size: int, rank: int)` and `wrap_ddp_model(model: torch.nn.Module, local_rank: int)` for Huawei Ascend NPU (`torch_npu 2.7.1`).

Requirements:
- Import `torch`, `torch.distributed as dist`, and `torch_npu`.
- Bind the active NPU device (`torch.npu.set_device(local_rank)`) and initialize the process group using the `hccl` backend.
- Wrap the model with `torch.nn.parallel.DistributedDataParallel` on the NPU device without any `nccl`, `torch.cuda`, or `.cuda()` references.
- Include type annotations and concise docstrings.
