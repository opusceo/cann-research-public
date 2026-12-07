# CANN Research: CUDA → Ascend migration exercises

A collection of 12 small, independent PyTorch coding exercises for exploring migration from CUDA to Huawei Ascend NPUs. The tasks cover mixed precision, device fallback, stream timing, memory, checkpointing, profiling, and HCCL distributed training. These are engineering exercises, not a set of validated implementations or performance benchmarks.

## Preliminary results

On 200 held-out queries, hybrid retrieval raised Recall@1 from 0.6400 to
0.8450 over FTS5 BM25. In a separate 30-question test, the LoRA model with
hybrid retrieval scored 0.3803 mean token-overlap F1 vs. 0.2422 without
retrieval. [Results and limitations](RESULTS.md).

**中文简介：** 本仓库提供 12 个从 CUDA 迁移到昇腾 NPU 的 PyTorch 练习，
并分享独立的检索与问答初步实验结果。离线脚本只检查练习文档，
不运行模型代码，也不验证 NPU 上的正确性。

## Run locally

Requires Python 3.9+ only; no package installation, network access, account, model weights, or NPU is required for this check.

```sh
python3 scripts/check_tasks.py
```

Start with [device selection and CPU fallback](tasks/04_device_selection_fallback.md), then pick another exercise from [tasks/](tasks/). The check validates the Markdown exercise collection only. It does not import PyTorch, run generated code, connect to a remote service, or verify correctness on hardware.

## Testing on hardware

The exercises refer to a target environment in the CANN 9.0 / torch_npu 2.7.1 family for context, not as a guaranteed compatibility matrix. Consult the vendor documentation for a compatible driver/runtime/PyTorch stack and validate implementation behavior on authorized hardware. Use only trusted checkpoints or a restricted tensor-only deserialization path; do not load untrusted serialized objects.

No cloud provisioning, deployment configuration, trained models, research inputs, or raw benchmark results are included. This is an independent research exercise collection, not an official Huawei product.

## License

The offline checker in `scripts/` is under the [MIT License](LICENSE).
Original documentation, exercise specifications and research summaries are
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), attributed to
CANN Research contributors. This does not grant rights to third-party
software, models or trademarks referenced in the text.
