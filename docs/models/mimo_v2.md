# MiMo V2.6 recipes (`mimo_v2`)

Both checkpoints share MXFP4 experts, block-FP8 dense projections, BF16 DFlash
draft (7 drafts, 8-position block consuming selected target features, packed
128-row target cap, 64-graph budget) and vision encoder (audio is not prepared;
resize bounds and normalization come from `preprocessor_config.json`),
1,048,576-token context, 128-token global-attention pages, sliding-window KV in
continuation rows, `--prompt-logprobs`, and
`SamplingDefaults(temperature=1.0, top_p=0.95, top_k=-1)`.

- **Checkpoints:**
  - `mimo-v2.6-pro-mopd`: `XiaomiMiMo/MiMo-V2.6-Pro-MOPD` (527.2 GiB stored /
    529.5 GiB device, TP2, TP4, or TP8).
  - `mimo-v2.6-flash-rl`: `XiaomiMiMo/MiMo-V2.6-Flash-RL@f657ba2f` (161.0 GiB
    stored / 162.2 GiB device, 48 layers, 256 experts, 4 global / 8
    sliding-window KV heads, 4-shard fused QKV -> TP2 or TP4 only; served as
    `MiMo-V2.6-Flash-RL`).
- **DGX Spark TP2 (`mimo-v2.6-flash-rl`):** Exceeds one Spark's DRAM; runs TP2
  across two Sparks over ConnectX-7 RoCEnante (rank 0 hub cache must hold the
  checkpoint including `dflash/`; Orbit transfers ~82 GiB to rank 1 once). At
  concurrency 16 with 8,192-token chunks on GB10, native loading takes
  93.9 GiB/rank with 9.9 GiB KV cache at the default 4 GiB reserve (image
  requests are unqualified on GB10).
- **Flags:** `--native-dense-activations`.
