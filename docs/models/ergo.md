# Amazon Ergo (`ergo`)

- **Checkpoints and topology:** Pure tensor-parallel preparation at TP4, TP8,
  or TP16, 1,048,576-token context, 128-token global pages, text-only (no
  vision), `--prompt-logprobs`, default concurrency 8 (max 64), 4,096-token
  prefill chunks, and `SamplingDefaults(temperature=1.0, top_p=0.99, top_k=-1)`:
  - `ergo`: `Amazon-FMR/Ergo@5700ec7d` (583.0 GiB stored / 589.0 GiB device
    including 6.03 GiB DSpark draft).
  - `ergo-mxfp8`: `Amazon-FMR/Ergo-mxfp8@badd2eca` (1,091.0 GiB stored /
    1,097.0 GiB device including DSpark draft).
- **Hybrid KV and speculation:** 48 sliding-window layers (512-token FP8 E4M3
  windows) plus 16 global layers (128-token FP8 E4M3 pages). DSpark
  (`Amazon-FMR/Ergo-dspark` or local `dspark/` directory) defaults to 8 drafts
  (packed 128-row target cap, 64-graph budget) and adds 5 BF16 paged layers to
  physical KV pages and partial-page continuation slots.
- **Flags:** `--no-stream-overlap`, `--native-dense-activations`.
