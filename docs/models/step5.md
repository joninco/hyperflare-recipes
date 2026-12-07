# Step-5 Preview (`step5`)

- **Checkpoint and topology:** `step5-preview-nvfp4` ->
  `stepfun-ai/Step-5-Preview-NVFP4` (367.1 GiB stored / 342.2 GiB device, TP4,
  TP8, or TP16, 1,048,576-token context, 128-token logical pages,
  `SamplingDefaults(temperature=1.0, top_p=0.95, top_k=-1)`). Prepares text,
  vision (504-pixel local crops and 728-pixel overview), `--prompt-logprobs`,
  and 3 causal MTP drafts (rectangular, 128-row cap, 21 graphs at default
  concurrency 32).
- **Precision and scales:** Checkpoint NVFP4 routed experts run W4A4; routed
  experts declared BF16 convert to NVFP4 at load and run b12x W4A16 (BF16
  activations). Shared, dense, and MTP gate/up weights pack and convert to
  MXFP8 at load (target selects BF16/quantized activations via autotuning; MTP
  keeps BF16 activations to bound predictor feedback rounding). Down and
  attention projections stay BF16 with FP32 residual accumulation. Paged and
  512-token sliding-window KV (including MTP) use unit-scale FP8 E4M3; live
  sliding candidates stay BF16 before FP8 commit. Attention output gating fuses
  into output/merge store (preserving BF16 attention and sigmoid rounding);
  SwiGLU clamps the gate after SiLU.
- **CSF scales and 4× GPU fit:** `--expert-scale-compression csf` losslessly
  compresses both W4A4 and converted W4A16 routed-expert scales using one
  shared pair of zero-initialized expansion buffers (~6% estimated weight
  reduction; concurrency 16 / MTP3 / vision fits on 4× RTX PRO 6000 Blackwell).
  For tighter VRAM, cap rows with `--speculative-token-capacity 16
  --no-mtp-adaptive-verification`.
- **Fused one-shot TP reductions:** Within channel byte capacity, one-shot TP
  collectives fuse residual update and zero-centered RMSNorm (attention/dense
  MLP round to BF16 before residual add; routed MLP retains FP32; MLP reductions
  consume the next layer's input norm weight). DMA prefill and hierarchical
  collectives keep separate reduction/norm kernels.
- **Template:** `hyperflare_recipes/recipes/step5/frontend.py` replaces
  `generation`/`endgeneration` training-span tags before applying its insertion
  patch.
- **Flags:** `--expert-scale-compression`, `--no-stream-overlap`,
  `--native-dense-activations`.
