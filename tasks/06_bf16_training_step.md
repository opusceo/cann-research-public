# Task 06: BFloat16 Mixed-Precision Training Step on Ascend 910C

Implement a Python module with `bf16_train_step(model: torch.nn.Module, optimizer: torch.optim.Optimizer, x: torch.Tensor, target: torch.Tensor, loss_fn, max_grad_norm: float = 1.0) -> float` for Ascend 910C (`torch_npu 2.7.1`).

Requirements:
- Import `torch` and `torch_npu`.
- Run forward pass inside `torch.npu.amp.autocast(dtype=torch.bfloat16)` (or `torch.amp.autocast("npu", dtype=torch.bfloat16)`), compute backward pass, clip gradients via `torch.nn.utils.clip_grad_norm_`, step optimizer, and return `float(loss.detach().item())`.
- Contain zero `torch.cuda`, `.cuda()`, or `"cuda"` references.
- Include type annotations and concise docstrings.
