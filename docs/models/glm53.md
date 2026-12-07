# GLM 5.3 Flash (`glm53`)

Supports TP1, TP2, and TP4 (including single-GPU TP1 on DGX Station),
1,048,576-token logical context, 256-token pages, 4,096-token default prefill
chunks, vision (replicated tower merging 4 patches per feature, 64–32,768 patch
capacities, 8,192-feature reusable window), and rectangular MTP speculation
(5 drafts default, max 7, 128-row cap). Sampling defaults follow the model card:
`temperature=1.0`, `top_p=0.95`, `top_k=-1`, with declared ranges
`temperature in [0.95, 1.0]` and `top_p in [0.95, 1.0]`. Default chat-template
reasoning effort is `max`.

## Checkpoints and precision differences

| Alias | Repository | Stored / Device | Target & draft arithmetic |
| --- | --- | ---: | --- |
| `glm-5.3-flash` | `nvidia/GLM-5.3-Flash-FP4-Local` | 165.2 / 165.2 GiB | MXFP8 KDA Q/K/V, dense MLPs, and vocab head (shared by draft); block-FP8 (FP32 scales) MLA and shared experts; BF16 recurrent gates/indexer/MLA absorption; CSF NVFP4 target experts run A16 decode + A4 prefill (`B12X_W4A16_A4_PREFILL=1`; SM103 uses A4 at all sizes), draft experts run A16. |
| `glm-5.3-flash-nvfp4` | `local-inference-lab/GLM-5.3-Flash-NVFP4` | 184.4 / 184.4 GiB | BF16 text/vision projections and target vocab head; plain calibrated NVFP4 target experts run A4 at every batch size; MXFP8 draft experts run A8 (rejected on SM103 unless `--no-mtp`); load-time NVFP4 copy of vocab head for draft proposals (+`~85 MiB`/rank at TP4). |

- **Canonical template for `glm-5.3-flash-nvfp4`:** Replaces the checkpoint's
  bundled copy (which renders literal `None` for tool-only null-content
  messages) with
  `zai-org/GLM-5.3-Flash@46a050bec13002ad29ee795c16e61cf4fa3c4a9c` fetched via
  the hub cache before ranks start. Offline hosts must pre-populate that
  revision in the hub cache (`hf download zai-org/GLM-5.3-Flash
  chat_template.jinja --revision 46a050bec13002ad29ee795c16e61cf4fa3c4a9c
  --cache-dir <hub_cache>`).
- **Qualification (`glm-5.3-flash-nvfp4`):** Qualified at TP4 on four SM120 GPUs
  only (text first-token logprobs within vLLM run-to-run spread; GIF/JPEG color
  answers are less reliable than vLLM). TP1, TP2, SM103, and SM121 remain open
  in [docs/TODO.txt](../TODO.txt).

## Recipe-specific flags (`Glm53Parameters`)

- `--enable-offload` (`--offload-only`, `--offload-predictor`): unified
  fixed-residency + 3-tier MoE offload export on SM120/SM121.
- `--row-shard-prefill` / `--row-shard-attention`: row-sharded prefill and
  optional sequence-parallel KDA/MLA attention (`--row-shard-attention` requires
  `--row-shard-prefill`).
- `--draft-projection-quantization nvfp4`: quantizes eligible BF16 MTP draft
  projections to NVFP4.
- `--no-context-parallel`, `--no-stream-overlap`, `--native-dense-activations`.

## Prefill context transport race

Context-parallel prefill builds each layer's global latent slab via either
**peer pull** (default, reads peer caches directly) or **ring byte gather**
(packs 65,536-record windows per rank via an 8-CTA b12x neighbor ring kernel).
On single-host SM120 TP4 with compiled forwards and `--autotune-effort
default|audit` (disabled by `--autotune-effort off`, `--no-compile`,
`--no-context-parallel`, other architectures/TP sizes, or cross-host RoCE),
preparation runs `"Tune prefill context transport"`, comparing mean latency over
5, 8,191, and full-slab positions (requiring exact latent/padding equality and
identical rank selection; logged under `context_compositions`).

- **Tradeoffs and cache:** The ring adds a `132 MiB` record window per GPU at
  TP4 (`65,536 * 528 B * 4`) and executes every slab window regardless of
  context length, making very short prompts slower than peer pull. Tuning cache
  keys exclude PCIe wiring; after re-cabling a host, clear
  `<kernel_cache>/b12x/preparation`.
- **Qualification:** Qualified on single-host 4× RTX PRO 6000 Blackwell (SM120,
  all-`NODE` PCIe topology) serving 258,000-token prompts on `glm-5.3-flash`.
  TP2, PCIe switches, SM121, and pre-race core compatibility remain open in
  [docs/TODO.txt](../TODO.txt).

---

# GLM 5.3 (`glm53_full`)

Prepares text-only 744B `GlmMoeDsaForCausalLM` checkpoints (78 target decoder
layers, one multi-token prediction draft layer, 256 routed NVFP4 experts per
sparse layer, and 21 sparse-attention indexer layers) at single-host TP8 on
SM120 or SM121 GPUs. Logical context is 1,048,576 tokens with 256-token pages,
4,096-token default prefill chunks, and rectangular MTP speculation (5 drafts
default, max 7, `draft_lag=1`, 128-row cap).

## Checkpoints and precision

| Alias | Repository | Stored / Device | Target & draft arithmetic |
| --- | --- | ---: | --- |
| `glm-5.3` | `local-inference-lab/GLM-5.3-NVFP4-CSF@a4d406932f2db96db8e852867c7939f448e0cd6f` | 412.4 / 412.4 GiB (CSF) / 432.9 GiB (native) | Lossless `lil-nvfp4-csf-checkpoint/1` routed-expert scales (requires `ignition` NVFP4-CSF reader support); NVFP4 target experts run A16 decode + calibrated A4 prefill (`B12X_W4A16_A4_PREFILL=1`); BF16 draft layer (`18.5 GiB`). |
| `glm-5.3-nvfp4` | `local-inference-lab/GLM-5.3-NVFP4@cca10d1586255195d3279785fc85577bfc1e9227` | 432.9 / 432.9 GiB (native) | Identical weight values in plain safetensors; defaults to `--expert-scale-compression csf` (compressing scales at load) or `--expert-scale-compression native`. |

- **Reductions and guarded FlashInfer #130 decode paths:** Prefill graphs of at
  least 512 rows reduce through the copy-engine DMA ring
  (`create_dma_all_reduce_runtime`); smaller prefill and decode graphs reduce
  through the PCIe all-reduce channel. Target decode detects available
  `b12x` interfaces at preparation time without requiring a `uv.lock` pin bump:
  - **Residual reduction and normalization:** When the PCIe one-shot channel
    exposes shard-owner cyclic reduction order (`round_before_weight`,
    `reduction_order`, `trigger_dependents`), fused all-reduce/RMSNorm handles
    up to 16 rows in one call; otherwise eligible reductions slice to at most
    8 rows (or fall back to separate reduction + RMSNorm when layout checks
    fail).
  - **Router and shared-expert projections:** On routed NVFP4 layers with a
    shard-owner attention reduction and aligned contiguous BF16 weights, the
    reduction triggers a dependent weight-first projection when
    `b12x.gemm.weight_first_projection` is present, producing FP32 router
    logits and BF16 shared gate/up values; otherwise both projections run
    separately.
  - **Sparse attention output:** Requests head-major decode layout on both
    locked FlashInfer and builds exposing `sparse_mla.run(..., out=...)`. When
    `out=` is supported, decode writes directly into a 16-byte-aligned
    destination with clear negation/conjugation bits and storage disjoint from
    live inputs, bound cache/sink, and scratch (using disjoint staging if fixed
    LSE/value copies partially overlap).
- **Recipe-specific flags (`Glm53FullParameters`):**
  - `--expert-scale-compression csf|native` (default `csf`).
  - `--draft-head-quantization nvfp4` and `--draft-experts-quantization nvfp4`:
    optional load-time NVFP4 quantization for draft proposals while leaving
    target verification in BF16.
- **Qualification:** Qualified on single-host 8× RTX PRO 6000 Blackwell Max-Q
  (SM120, all eight GPUs at PCIe Gen5 x16) for `glm-5.3` at TP8 without decode
  context parallelism:
  - `ModelWeights.load` with `--expert-scale-compression csf` vs `native`:
    `60.222 GB` vs `62.805 GB` per rank on `GLM-5.3-NVFP4-CSF` (`-2.583 GB`/rank,
    `-20.661 GB` total) and `60.249 GB` vs `62.773 GB` per rank on
    `GLM-5.3-NVFP4` (`-2.525 GB`/rank, `-20.196 GB` total).
  - With the optional FlashInfer #130 decode paths enabled on a local test build
    rebasing `local-inference-lab/flashinfer#130` (`994df9c4f..35b5be28b`) onto
    `188f7830a876`: an exported `glm-5.3` core served via `flare run` loads
    `448.0 GiB` weights (`58.18–58.20 GiB` loaded / `36.25–36.27 GiB` cache
    budget per GPU; `289.2 GiB` KV cache / `699,904` tokens / `2,550` snapshot
    slots), passes all five server tests, matches greedy predictions at 2,722
    tokens (`|Δlp| = 0.0054`) and 131,072 tokens (`|Δlp| = 0.000004`, `27.55s`
    prefill), and reduces mean GPU round latency across paired interleaved
    A-B-B-A greedy (`top_k=1`) serving runs against the baseline TP8 recipe
    exported on the same FlashInfer test build:
    - `c=1`: `15.102 -> 14.217 ms/round` (`-5.86%`), `147.0 -> 177.5 tok/s` (`+20.70%`).
    - `c=4`: `23.397 -> 20.906 ms/round` (`-10.65%`), `331.9 -> 333.1 tok/s` (`+0.39%`).
    - `c=8`: `25.888 -> 23.043 ms/round` (`-10.99%`), `437.8 -> 494.4 tok/s` (`+12.93%`).
    - `c=16`: `43.093 -> 35.822 ms/round` (`-16.87%`), `574.9 -> 586.4 tok/s` (`+2.00%`).
  - On locked FlashInfer without FlashInfer #130, the guarded fallback and
    head-major paths pass CPU and SM120 component CUDA suites; full 744B export
    and serving with the head-major decode layout on locked FlashInfer, full
    export/serving of `glm-5.3-nvfp4`, and SM121 qualification remain open in
    [docs/TODO.txt](../TODO.txt).
