# DLeap

<p align="center">
  <a href="https://huggingface.co/lamda-effml"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-lamda--effml-yellow" alt="Hugging Face"></a>
  <a href="https://github.com/LAMDA-effML/vllm-dleap/tree/dleap"><img src="https://img.shields.io/badge/vLLM-vllm--dleap-green" alt="vLLM"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Paper-Coming%20Soon-lightgrey" alt="Paper"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License"></a>
</p>

**DLeap** is a block-parallel speculative decoding framework grounded in a **retrieval perspective**: because a parallel backbone already captures most target tokens inside a small candidate pool per position, intra-block token dependencies can be restored by re-ranking these candidates with prompt context in parallel rather than generating tokens sequentially.

- **Conditional Refinement Layer (CRL)**: Re-attends in parallel to the cached prompt and draft-block context for top candidate predecessors across all positions to build conditional score tables, followed by a lightweight table walk to trace a coherent draft sequence at single-pass speed.
- **Calibrated Dynamic Verification (Null Candidate)**: Pairs CRL's conditional probabilities with a lightweight *Null Candidate* probe that estimates recall misses—when the target token falls outside the candidate pool—to truncate low-acceptance draft suffixes and avoid wasted target compute under high concurrency.
- **Role-Aligned Loss**: Trains all components jointly from scratch to resolve the conflict between recall and selection—prioritizing broad candidate recall in the backbone, conditional accuracy in CRL, and acceptance calibration in the Null Candidate probe.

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
| **Paper** | *Coming soon* | Research paper on DLeap |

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
- [ ] Paper

---

## Citation

The paper is coming soon. In the meantime, if you use our checkpoints or inference engine, please cite this repository:

```bibtex
@misc{lamda2026dleap,
  title  = {{DLeap: Block-Parallel Speculative Decoding via Conditional Refinement}},
  author = {{LAMDA-effML}},
  year   = {2026},
  url    = {https://github.com/LAMDA-effML/DLeap}
}
```

## License

This project is released under the [Apache 2.0 License](LICENSE).
