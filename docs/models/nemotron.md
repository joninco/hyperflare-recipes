# Nemotron 3.5 recipes (`nemotron_h`)

Both checkpoints share `NemotronH_Omni_Reasoning_V3`, 262,144-token context,
128-token pages, C-RADIO still-image vision (video is not prepared),
`SamplingDefaults(temperature=1.0, top_p=0.95, top_k=-1, min_p=0.0)`,
default concurrency 32 (max 64), 4,096-token prefill chunks, `--prompt-logprobs`,
and LiLiCorr speculation (7 drafts default, packed 128-row target cap, 64-graph
budget). Supports `ignition bench nemotron-bolt-24gb` at TP1.

- **Checkpoints:**
  - `nemotron-bolt-24gb`: `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB`
    (22.4 GiB stored / 23.3 GiB device, TP1 SM120/SM121; pairs with
    `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr`).
  - `nemotron-3.5-super-vl-nvfp4`:
    `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` (69.8 GiB stored /
    69.4 GiB device, TP1 or TP2; skips the 1.65 GiB MTP tensors and video
    embedder, loading backbone, C-RADIO with `vision_final_layernorm`, and
    LiLiCorr draft).
- **Execution and state:** Mamba-2 prefill uses b12x packed selective scan;
  decode and verification use FlashInfer state updates. Continuation rows retain
  BF16 recurrent state, convolution history, partial FP8 KV pages, and LiLiCorr
  context/rollback records. Routing excludes padded target rows via valid-token
  counts. Shared experts overlap routing and routed experts through 64 rows
  (serial above 64 rows), and LiLiCorr's separately scaled NVFP4 gate/up
  projections overlap (`--no-stream-overlap` serializes both).
- **Flags:** `--no-stream-overlap`, `--native-dense-activations`.
