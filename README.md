# DLeap

<p align="center">
  <a href="https://huggingface.co/lamda-effml"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-lamda--effml-yellow" alt="Hugging Face"></a>
  <a href="https://github.com/LAMDA-effML/vllm-dleap/tree/dleap"><img src="https://img.shields.io/badge/vLLM-vllm--dleap-green" alt="vLLM"></a>
  <a href="https://arxiv.org/abs/2612.49871"><img src="https://img.shields.io/badge/arXiv-2612.49871-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License"></a>
</p>

**DLeap** (*Scaling Parallel Speculative Decoding via Conditional Context Retrieval*) is a block-parallel speculative decoding framework grounded in a **retrieval perspective**: because one parallel backbone pass already captures most target tokens inside a compact candidate pool per position, strong inter-token causality can be restored in parallel by querying cached context across candidate predecessors rather than generating tokens sequentially.

- **Conditional Refinement Layer (CRL)**: Queries the cached context (read-only KV) in parallel across top candidate predecessors at all draft positions to score each candidate pool, followed by a fast table walk that selects a coherent draft sequence at single-pass speed.
- **Role-Aligned Loss**: Trains all components jointly from scratch to decouple their inference-time roles, prioritizing broad candidate recall in the backbone, conditional selection accuracy in CRL, and acceptance calibration in the Null Candidate probe.
- **Calibrated Dynamic Verification (Null Candidate)**: Pairs CRL's conditional probabilities with a lightweight *Null Candidate* probe that estimates recall misses when the target token falls outside the candidate pool, truncating low-acceptance draft suffixes to avoid wasted target compute under high concurrency.

<p align="center">
  <img src="assets/dleap-architecture.png" alt="DLeap: Recall, Rerank (CRL), and Calibrated Dynamic Verification" width="100%">
</p>

---

## Resources

| Resource | Link | Description |
| :--- | :--- | :--- |
| **Inference Engine** | [`LAMDA-effML/vllm-dleap`](https://github.com/LAMDA-effML/vllm-dleap/tree/dleap) | vLLM integration (`dleap` branch) with Fixed-Length & Null Candidate Dynamic Verification |
| **Model Checkpoints** | [`huggingface.co/lamda-effml`](https://huggingface.co/lamda-effml) | Pretrained DLeap drafter checkpoints, evaluation results, and serving notes |
| **Training Code** | *Coming soon* | Training codebase will be released in this repository |
| **Paper** | [`arXiv:2612.49871`](https://arxiv.org/abs/2612.49871) | *DLeap: Scaling Parallel Speculative Decoding via Conditional Context Retrieval* |

---

## Model Zoo

See each Hugging Face model card for evaluation results, serving recipes, and usage notes.

| Model | Target | Block&nbsp;Size | Status |
| :--- | :--- | :---: | :--- |
| [**Qwen3.8&#8209;27B&#8209;DLeap**](https://huggingface.co/lamda-effml/Qwen3.8-27B-DLeap) | Qwen3.8&#8209;27B | 8&nbsp;(N=7) | ✅&nbsp;Released |
| [**Qwen3&#8209;8B&#8209;DLeap&#8209;b8**](https://huggingface.co/lamda-effml/Qwen3-8B-DLeap-b8) | Qwen3&#8209;8B&nbsp;(non&#8209;thinking) | 8&nbsp;(N=7) | ✅&nbsp;Released |
| Qwen4&#8209;35B&#8209;A3B&#8209;DLeap | Qwen4&#8209;35B&#8209;A3B | — | 🚧&nbsp;Coming&nbsp;Soon |

---

## Quick Start (vLLM)

Install [`LAMDA-effML/vllm-dleap`](https://github.com/LAMDA-effML/vllm-dleap/tree/dleap) (`dleap` branch) using vLLM's official precompiled binaries (no C++/CUDA compilation required):

```bash
git clone -b dleap https://github.com/LAMDA-effML/vllm-dleap.git
cd vllm-dleap
VLLM_USE_PRECOMPILED=1 pip install -e .
```

Serve with `vllm serve` (enable `"enable_adaptive_verification": true` under medium/high concurrency to activate Null Candidate dynamic verification):

```bash
vllm serve Qwen/Qwen3.8-27B-FP8 \
  --speculative-config '{
    "method": "dflash",
    "model": "lamda-effml/Qwen3.8-27B-DLeap",
    "num_speculative_tokens": 7,
    "draft_sample_method": "probabilistic",
    "enable_adaptive_verification": true
  }'
```

---

## Roadmap

- [x] vLLM inference engine with Fixed-Length & Null Candidate Dynamic Verification ([`LAMDA-effML/vllm-dleap`](https://github.com/LAMDA-effML/vllm-dleap/tree/dleap))
- [x] Pretrained checkpoints for `Qwen3.8-27B` and `Qwen3-8B (non-thinking)` on [Hugging Face](https://huggingface.co/lamda-effml)
- [ ] `Qwen4-35B-A3B-DLeap` checkpoint
- [ ] Training codebase
- [x] Paper ([`arXiv:2612.49871`](https://arxiv.org/abs/2612.49871))

---

## Citation

If you find DLeap useful in your research or deployment, please cite our paper:

```bibtex
@article{wu2026dleap,
  title   = {{DLeap: Scaling Parallel Speculative Decoding via Conditional Context Retrieval}},
  author  = {Hao-Cong Wu and Yu-Yang Qian and Song Yuan and Kunling He and Lanxiang Hu and Changyi Wan and Wuxun Xie and Daxin Jiang and Hao Zhang and Yibo Zhu and Peng Zhao},
  journal = {arXiv preprint arXiv:2612.49871},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.49871}
}
```

## License

This project is released under the [Apache 2.0 License](LICENSE).
