# Universal Conditioner Adapter for Ming Image 0.2 Design

Maps multi-layer hidden states from an external 27B source encoder into Ming Image 0.2 Design's `Ling-mini-2.0` dual-stream conditioning space (`direct_context [L, 3840]` + `cap_feats [256, 2560]`) for graphic design, posters, UI mockups, and bilingual English/Chinese typography without loading the 12.8 GB target text encoder into ComfyUI VRAM.

## Specification (`v1`)

| Field | Value |
| --- | --- |
| Adapter file (`neroued` stock) | [`unicond-ming02-v1-neroued.safetensors`](https://huggingface.co/igorls/universal-conditioner/blob/main/ming-image-0.2/unicond-ming02-v1-neroued.safetensors) (`482.51 MiB` / `505,944,280` bytes, sha256 `30bdf62bb719ebaeff2ca02c4c66e4fb94e3ad00c3e2ea95a53c84224f985b95`) |
| Adapter file (`orcarouter` uncensored) | [`unicond-ming02-v1-orcarouter.safetensors`](https://huggingface.co/igorls/universal-conditioner/blob/main/ming-image-0.2/unicond-ming02-v1-orcarouter.safetensors) (`482.51 MiB` / `505,944,296` bytes, sha256 `28e9ddb431ea482217572dd71f3c6a8ffc4bd5da2c3a8c5c8399df7908892a21`) |
| Recommended source model | [neroued/Qwen3.8-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) (`qwen3_8_27b_nvfp4.ninfer`, sha256 `74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82`) |
| Also supported source model | [igorls/Qwen3.8-27B-Uncensored-NVFP4-NInfer](https://huggingface.co/igorls/Qwen3.8-27B-Uncensored-NVFP4-NInfer) (`qwen3_8_27b_orcarouter_nvfp4.ninfer`, sha256 `50f2e407a2a6ee6b049a41de2724119cb4bbcb189ba14445babdd2ff5d56a384`) |
| Tapped source layers | `[3, 7, 15, 23, 35, 51, 55, 63]` |
| Target space | Ming Image 0.2 Design (`Ling-mini-2.0` / BailingMoE-V2, 157k ByteLevel BPE, `direct_context d_out = 3840`, `cap_feats [256, 2560]`) |
| Vocabulary alignment | Token spans aligned by UTF-8 bytes (`unpack_n_to_1 = "last"`, NFC/whitespace-normalized span matching) |
| Target embedding lookup | Target encoder's `embed_tokens.weight` + `tokenizer_json` read from disk (`ming_image_0.2_ling_mini_2.0_w4a8.safetensors`, not loaded onto GPU) |
| Architecture | Per-layer Multi-Block dense Ridge (`43008 -> 3840`, FP16) + 4-layer `d_model = 1280` (`20` heads, `84.6M`, BF16) `BidirectionalSeqConnector` (`seq_input = "base_plus_emb"`, QK-Norm, RMSNorm, LayerScale `0.1`, split-span embeddings) trained with centered full 2-layer `context_refiner` J-Space loss (`refiner_pred_cap = "mean"`, `dit_lw = 0.08`, `cap_x = 0.12`) + FP32 `prefix_out [20, 3840]`, `cap_mean [256, 2560]`, `empty_cap_out`, `empty_direct_out`, and per-channel clamps |

## Key architecture findings

- **Stream 1 (`direct_context`) vs Stream 2 (`cap_feats`)**: Stream sensitivity probes showed that `direct_context` carries ~99% of semantics, layout, style, and EN/ZH typography, while the training-mean `cap_mean` carries `99.989%` of raw `cap_feats` L2 energy. Inside Ming DiT's 2-layer bidirectional `context_refiner`, `direct_context` transfers `~70%` of prompt-dependent `cap` variance into the 256 query slots even with a constant FP32 `cap_mean`.
- **Why `--cap-skip` beats a 256-query resampler**: On a controlled 6-way ablation over the 16-prompt stress suite, on identical `A5` Stream 1 (`direct_context`) weights, constant FP32 `cap_mean` (`alpha = 0.0`, `14.72 dB`) outperformed both an 81M 4-layer `QueryResampler` (`alpha = 1.0`, `14.64 dB`, `+0.08 dB`) and 100% oracle ground-truth native `cap_feats` (`14.56 dB`, `+0.16 dB`). Training Stream 1 directly with `--cap-skip` and `refiner_pred_cap = "mean"` compensation (`A4`) further widened the win over `A5` (`+QueryResampler`) to `+0.52 dB` PSNR and `+0.0158` SSIM while saving `157.5 MB` disk and `189 MiB` VRAM.
- **Centered 2-layer `context_refiner` J-Space loss**: `context_refiner` outputs carry `~95.6%` constant DC energy on `direct_var` tokens (`cos ~ 0.9986`), which attenuated uncentered refiner gradients by >12x. Centering `ming_refiner_direct_loss` by the training-split FP32 refiner mean with balanced weight (`dit_lw = 0.08`, `cap_x = 0.12`) plus causal-suffix weighting (`--suffix-weight 2.5`) and split-typography weighting (`--split-typo-weight 3.5`) raised every held-out metric simultaneously and recovered CFG subject fidelity on edge-case prompts.
- **Zero-cost exact empty-prompt CFG uncond**: Empty or whitespace-only prompts (`""`, `"  \n"`) return the exact native `Ling-mini-2.0` FP32 `empty_cap_out` and `empty_direct_out` tensors in `0.0 ms` with zero HTTP round-trips (`cos = 1.0`, `relL2 = 0.0`).

## Calibration data and provenance

- **4,500 design prompts** (`4,050` train, `450` held-out; `406,916` variable tokens across `40` categories) covering posters, menus, UI/SaaS dashboards, mobile mockups, editorial packaging, bilingual EN+ZH typography (`779` with Chinese, `551` bilingual), quoted text (`2,388`), JSON/structured briefs (`140`), ultra-short (`428` <= 5 words), and long specifications (`420` >= 100 words / 150 tokens, up to `677` tokens).
- **Zero overlap** (`0` overlaps) between the calibration corpus and the 16-prompt held-out visual stress suite; `0` byte-span alignment mismatches across both `neroued` and `orcarouter` extractions.
- Target hidden states were extracted using `ming_image_0.2_ling_mini_2.0_w4a8.safetensors` (`FP16` target storage for high-range `cap_feats`). The adapter file contains only projection weights, normalization statistics, clamps, exact template prefix/empty-uncond anchors, and the sequence connector; no base model weights or training prompts are bundled.

## Held-out metrics (`v1`, 2x2 per-source & cross-source)

Evaluated via `projector.py` on the 10% held-out split (`450` prompts, `42,451` variable tokens) across all four fit/eval combinations of `neroued` (stock) and `orcarouter` (uncensored):

| Adapter (Fit) | Eval Source | ALL cos / R² | TYPO cos / R² | Split-Typo cos / R² | Suffix cos / R² | L0 TYPO R² | 2L Refiner ALL / TYPO R² | Refiner CAP q_R² |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v1-neroued`** | **`neroued`** | **`0.9457` / `+0.8701`** | **`0.9394` / `+0.8426`** | **`0.9207` / `+0.7925`** | **`0.9639` / `+0.8986`** | **`+0.8816`** | **`+0.9396` / `+0.8918`** | `+0.7042` |
| `v1-neroued` | `orcarouter` | `0.9448` / `+0.8679` | `0.9386` / `+0.8407` | `0.9196` / `+0.7898` | `0.9633` / `+0.8969` | `+0.8799` | `+0.9375` / `+0.8870` | `+0.7022` |
| `v1-orcarouter` | `neroued` | `0.9446` / `+0.8673` | `0.9385` / `+0.8400` | `0.9195` / `+0.7886` | `0.9633` / `+0.8972` | `+0.8795` | `+0.9375` / `+0.8866` | `+0.6990` |
| **`v1-orcarouter`** | **`orcarouter`** | **`0.9454` / `+0.8693`** | **`0.9391` / `+0.8417`** | **`0.9205` / `+0.7916`** | **`0.9637` / `+0.8986`** | **`+0.8807`** | **`+0.9390` / `+0.8883`** | `+0.7050` |

## Visual stress test (`v1-orcarouter` vs native `Ling-mini-2.0`)

Tested across 16 out-of-distribution seed-locked prompts (12 steps `euler`/`simple`, `ming_image_0.2_design_bf16.safetensors`) spanning small English print, bold display posters, bilingual ZH+EN layouts, multi-panel UI dashboards, spatial object-color binding, 2-word and 180-word length extremes, CFG `3.5` with empty and non-empty negatives + Unicode (`★`), and editorial photography:

- **Efficiency & contracts:** Median encode latency **`501.9 ms`** vs native `3,015.0 ms` (**6.0x faster**); peak encode CUDA VRAM **`936.0 MiB`** vs native `15,714.6 MiB` (**16.8x lower VRAM**); empty `""` CFG uncond exact (`cos = 1.0`, `relL2 = 0.0`, `0.0 ms`); 7/7 ComfyUI node contract checks passed.
- **Perceptual & semantic fidelity:** Mean `PSNR 14.96 dB`, `SSIM 0.7496`, `Edge-SSIM 0.7248`, `Lab dE 13.20`, `HSV 0.7527`, `VLM_cos 0.9801` (with `16/16` subjects preserved, including the CFG `3.5` synthwave cassette tape on prompt 14 at `VLM_cos 0.9820`).
- **Typography (100%-zoom human-verified):** **`86/86` (`100.0%`)** requested text targets rendered letter- and CJK-stroke-exact across all 14 text prompts, including small credits (`01`), bilingual Chinese serif & sans-serif (`青峰茶舍`, `明前龙井`, `台北设计周`, `未来工艺与数字美学`), dense UI numbers (`48,920`, `14.2 ms`, `99.98%`, `$12,480.50`, `SETTINGS`), `180`-word poster (`FLORA MECHANICA`), Unicode `★`, and curved bottle labels (`VERDANT LABS`).
- **Candid minor visual differences & residual quirks:** At fixed seeds, minor unprompted layout/filler artifacts can still differ from native `Ling-mini-2.0` even when all prompted text is exact — specifically, on `02_small_en_menu` two extra unprompted filler lines appeared below the four requested menu items with shifted prices on rows 3–4; `04_bold_poster_kinetic` added a small duplicate corner date (`RE26 • WEIMAR`); `06_bilingual_exhibition` added a small unprompted footer badge; and `07_ui_dashboard` / `08_ui_mobile_triptych` included minor unprompted filler subtext (`112 / FOR BALETAGE`).
- **Limits:** Text-to-image only (reference-image editing in `ming_image` raises `NotImplementedError`). Requires `ming_image_0.2_ling_mini_2.0_w4a8.safetensors` in `ComfyUI/models/text_encoders/` for on-disk `embed_tokens` and `tokenizer_json` lookup; loading fails without it.

## License

This adapter is distributed under the **MIT License** ([LICENSE](LICENSE)), matching `inclusionAI/Ming-Image-0.2-Design` and `inclusionAI/Ling-mini-2.0` (MIT). See [NOTICE](NOTICE).
