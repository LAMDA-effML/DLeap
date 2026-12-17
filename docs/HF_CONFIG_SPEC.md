# DLeap Hugging Face Checkpoint Specification (v1)

This document defines the unified `config.json` and `model.safetensors` schema for
open-source **DLeap** draft checkpoints compatible with
[`LAMDA-effML/vllm-dleap` (`dleap` branch)](https://github.com/LAMDA-effML/vllm-dleap/tree/dleap).

Following this specification guarantees:
- **Zero `trust_remote_code` required**: `model_type: "qwen3"` loads cleanly via standard `transformers.AutoConfig`.
- **Single-path vLLM loading**: `architectures: ["DLeapDraftModel"]` automatically routes to `DLeapQwen3ForCausalLM` and `DLeapSpeculator` under `speculative_config.method = "dflash"`.
- **Automatic Null Candidate Dynamic Verification**: `dflash_config.crl_null_probe = true` + embedded `model.null_probe.{weight,bias}` activates adaptive verification whenever `enable_adaptive_verification = true`, with no extra CLI flags or sidecar files.

---

## 1. `config.json` Schema

### 1.1 Top-Level Fields (Required)

| Field | Type | Description |
| :--- | :--- | :--- |
| `architectures` | `list[str]` | Must be `["DLeapDraftModel"]`. |
| `model_type` | `str` | Must be `"qwen3"` (uses standard Qwen3 draft backbone). |
| `block_size` | `int` | Draft block size: $B = N + 1$ for standard fill-in (`sample_from_anchor = false`, e.g., `8` for $N = 7$), or $B = N$ for Shift-One (`sample_from_anchor = true`, e.g., `7` for $N = 7$). |
| `vocab_size` | `int` | Target vocabulary size (shared with target `embed_tokens` and `lm_head`). |
| `hidden_size` | `int` | Draft model hidden dimension $D$. |
| `intermediate_size` | `int` | Draft backbone SwiGLU FFN intermediate dimension. |
| `num_hidden_layers` | `int` | Number of parallel recall backbone layers (default: `5`). |
| `num_attention_heads` | `int` | Number of query attention heads $H_q$ (shared by backbone and CRL). |
| `num_key_value_heads` | `int` | Number of KV attention heads $H_{kv}$ (GQA). |
| `head_dim` | `int` | Per-head dimension $d_h$ (e.g., `128`). |
| `hidden_act` | `str` | Activation function (must be `"silu"`). |
| `rms_norm_eps` | `float` | RMSNorm epsilon (e.g., `1e-06`). |
| `rope_theta` | `float` | RoPE base frequency (matched to target model). |
| `max_position_embeddings` | `int` | Maximum supported context length. |
| `attention_bias` | `bool` | Whether Q/K/V/O projections use bias (`false`). |
| `attention_dropout` | `float` | Attention dropout (`0.0`). |
| `tie_word_embeddings` | `bool` | Must be `false` (embeddings and LM head are shared from the target model). |
| `is_causal` | `bool` | Must be `false` (block-parallel non-causal attention; **required** for SWA models so vLLM does not default `sliding_attention` layers to causal). |
| `torch_dtype` | `str` | Checkpoint weight dtype (`"bfloat16"`). |
| `use_cache` | `bool` | Must be `true`. |
| `target_hidden_size` | `int` | Target model hidden dimension (used to size `model.fc`: `len(target_layer_ids) * target_hidden_size -> hidden_size`). Required when target and draft hidden sizes differ. |
| `target_num_hidden_layers` | `int` | Total number of layers in the target model (metadata / sanity check). |
| `dflash_config` | `object` | DLeap-specific configuration block (Section 1.3). |

### 1.2 Top-Level Sliding Window Attention (SWA) Fields (Optional)

Include all four fields together **only** when the draft backbone uses sliding-window context attention (e.g., `Qwen3.8-27B-DLeap`, `Qwen4-35B-A3B-DLeap`); omit them for full-context attention (e.g., `Qwen3-8B-DLeap-b8`):

| Field | Type | Example (SWA-2048) |
| :--- | :--- | :--- |
| `use_sliding_window` | `bool` | `true` |
| `sliding_window` | `int` | `2048` |
| `max_window_layers` | `int` | `5` (equal to `num_hidden_layers`) |
| `layer_types` | `list[str]` | `["sliding_attention", ..., "sliding_attention"]` (length `num_hidden_layers`) |

### 1.3 `dflash_config` Fields

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `target_layer_ids` | `list[int]` | Yes | 0-indexed target decoder layer IDs whose hidden states are concatenated and projected by `model.fc` (typically 5 evenly spaced layers). |
| `mask_token_id` | `int` | Yes | Token ID used for `[MASK]` draft slots in the target vocabulary. |
| `selector_top_k` | `int` | Yes | Candidate pool size $K$ recalled per draft position (default: `16`). |
| `conv_kernel_size` | `int` | Yes | Grouped causal depthwise conv taps in backbone (`2` for 2-tap conv, `0` to disable). |
| `conv_group_size` | `int` | If conv > 0 | Channel group size for grouped depthwise conv (default: `16`). |
| `crl_mlp_hidden` | `int` | Yes | SwiGLU FFN intermediate width in `CRLayer` (typically equal to `hidden_size`). |
| `crl_pred_topk` | `int` | Yes | Number of top candidate predecessors $K_a$ refined per position in parallel (default: `4`). |
| `crl_null_probe` | `bool` | Yes | `true` if `model.null_probe.{weight,bias}` is embedded in `model.safetensors`. |
| `crl_null_probe_steps` | `int` | If probe = true | Number of draft positions $N$ covered by `model.null_probe.bias` (e.g., `7`). |
| `sample_from_anchor` | `bool` | Optional | Set to `true` for Shift-One block layout (`block_size == N`, where slot 0 predicts draft token 1 from the anchor token). Default: `false` (`block_size == N + 1`). |

> **Hygiene rule**: Do **not** export internal training/ablation flags (e.g., `scratch_*`, `selector_hyp_*`, `stream_*`, `inject_*`, `plan_*`, `ra_*`, `num_target_layers`) into the released `config.json`.

---

## 2. `model.safetensors` Weight Key Specification

All weights are exported in a single `model.safetensors` file (or sharded safetensors with `model.safetensors.index.json`).

| Component | Weight Keys | Shape / Notes |
| :--- | :--- | :--- |
| **Target Feature Fusion** | `model.fc.weight` | `[D, len(target_layer_ids) * target_hidden_size]` |
| | `model.hidden_norm.weight` | `[D]` |
| **Backbone Layers** (`i = 0 .. L-1`) | `model.layers.{i}.input_layernorm.weight` | `[D]` |
| | `model.layers.{i}.self_attn.{q,k,v,o}_proj.weight` | Q/O: `[H_q*d_h, D]` / `[D, H_q*d_h]`; K/V: `[H_kv*d_h, D]` |
| | `model.layers.{i}.self_attn.{q,k}_norm.weight` | `[d_h]` |
| | `model.layers.{i}.post_attention_layernorm.weight` | `[D]` |
| | `model.layers.{i}.mlp.{gate,up,down}_proj.weight` | `[intermediate_size, D]` / `[D, intermediate_size]` |
| **2-Tap Conv** (if `conv_kernel_size = 2`) | `model.layers.{i}.attention_conv.kernel_projection.weight` | `[2 * D // conv_group_size, D]` |
| | `model.layers.{i}.mlp_conv.kernel_projection.weight` | `[2 * D // conv_group_size, D]` |
| **Final Norm** | `model.norm.weight` | `[D]` (shared by backbone recall head and CRL output) |
| **Conditional Refinement Layer (`CRLayer`)** | `model.layers.{L-1}.crl.norm_e.weight`, `model.layers.{L-1}.crl.w_e.weight` | `[D]`, `[D, D]` (predecessor embedding injection, attached to final backbone layer `L - 1`) |
| | `model.layers.{L-1}.crl.norm1.weight` | `[D]` |
| | `model.layers.{L-1}.crl.q_proj.weight`, `model.layers.{L-1}.crl.q_norm.weight`, `model.layers.{L-1}.crl.o_proj.weight` | Q-only read-only attention over final backbone KV |
| | `model.layers.{L-1}.crl.norm2.weight` | `[D]` |
| | `model.layers.{L-1}.crl.gate_proj.weight`, `model.layers.{L-1}.crl.up_proj.weight`, `model.layers.{L-1}.crl.down_proj.weight` | `[crl_mlp_hidden, D]` / `[D, crl_mlp_hidden]` |
| **Null Candidate Probe** (if `crl_null_probe = true`) | `model.null_probe.weight` | `[D]` (`float32` recommended) |
| | `model.null_probe.bias` | `[crl_null_probe_steps]` (`float32` recommended) |

> **Weight key prefix**: Canonical HF exports use the `model.` prefix shown above (matching `DLeapQwen3ForCausalLM`). For backward compatibility with legacy bare-key exports (`fc.weight`, `layers.*`, `null_probe.*`), `vllm-dleap`'s loader transparently accepts both forms.
>
> **Shared vocabulary weights**: `model.embed_tokens.weight` and `lm_head.weight` are shared from the target model at runtime in `vllm-dleap` and do not need to be duplicated in the draft checkpoint (if present in legacy exports, they are ignored/overridden by the target weights).

---

## 3. Model Comparison & Export Templates

| Field | `Qwen3-8B-DLeap-b8` | `Qwen3.8-27B-DLeap` | `Qwen4-35B-A3B-DLeap` |
| :--- | :--- | :--- | :--- |
| `block_size` / `sample_from_anchor` | `8` / `false` | `8` / `false` | `7` / `true` (Shift-One) |
| `target_hidden_size` | `4096` | `5120` | `2048` |
| `target_num_hidden_layers` | `36` | `64` | `40` |
| `hidden_size` / `intermediate_size` | `4096` / `12288` | `5120` / `17408` | `2048` / `8192` |
| `num_attention_heads` / `num_key_value_heads` / `head_dim` | `32` / `8` / `128` | `32` / `8` / `128` | `32` / `8` / `128` |
| `vocab_size` | `151936` | `248320` | `248320` |
| `rope_theta` | `1000000.0` | `10000000.0` | `10000000.0` |
| `sliding_window` | *(omitted — full attn)* | `2048` | `2048` |
| `dflash_config.target_layer_ids` | `[1, 9, 17, 25, 33]` | `[5, 19, 33, 47, 61]` | `[19, 23, 27, 31, 35]` |
| `dflash_config.mask_token_id` | `151669` | `248070` | `248077` |
| `dflash_config.selector_top_k` | `16` | `16` | `64` |
| `dflash_config.conv_kernel_size` / `conv_group_size` | `2` / `16` | `2` / `16` | `0` / *(omitted)* |
| `dflash_config.crl_mlp_hidden` / `crl_pred_topk` | `4096` / `4` | `5120` / `4` | `6144` / `8` |
| `dflash_config.crl_null_probe` / `crl_null_probe_steps` | `true` / `7` | `true` / `7` | `true` / `7` |

### Reference `config.json` (SWA-2048 Template)

```json
{
  "architectures": ["DLeapDraftModel"],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "block_size": 8,
  "dflash_config": {
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "crl_mlp_hidden": 5120,
    "crl_null_probe": true,
    "crl_null_probe_steps": 7,
    "crl_pred_topk": 4,
    "mask_token_id": 248070,
    "selector_top_k": 16,
    "target_layer_ids": [5, 19, 33, 47, 61]
  },
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": 5120,
  "intermediate_size": 17408,
  "is_causal": false,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "max_position_embeddings": 262144,
  "max_window_layers": 5,
  "model_type": "qwen3",
  "num_attention_heads": 32,
  "num_hidden_layers": 5,
  "num_key_value_heads": 8,
  "rms_norm_eps": 1e-06,
  "rope_theta": 10000000.0,
  "sliding_window": 2048,
  "target_hidden_size": 5120,
  "target_num_hidden_layers": 64,
  "tie_word_embeddings": false,
  "torch_dtype": "bfloat16",
  "use_cache": true,
  "use_sliding_window": true,
  "vocab_size": 248320
}
```
