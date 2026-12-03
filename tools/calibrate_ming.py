"""Calibrate a Universal Conditioner dual-stream adapter for Ming Image 0.2 Design.

Fits BOTH conditioning streams expected by ComfyUI's MingImage (Lumina2/Z-Image) DiT:
  1. `direct_context` [B, L_prefix + L_var, 3840]:
     - Exact constant 20-token causal system/HUMAN prefix (`prefix_out`, FP32)
     - Exact constant empty-prompt CFG uncond (`empty_direct_out`, `empty_cap_out`, FP32)
     - Multi-Block Ridge (independent lambda per Qwen3.8 tap layer + Bailing `embed_tokens`),
       with balanced DiT-weighted low-rank SVD (`--rank`, e.g. 1024)
     - 5-Fold Out-of-Fold `BidirectionalSeqConnector` (`base` or `base_plus_emb`, `(split_pos, split_len)`,
       optional QK-Norm / RMSNorm / LayerScale / EMA) supervised via Ming DiT's ENTIRE frozen
       2-layer `context_refiner` (`cap_embedder + 2L JointTransformerBlock` J-Space loss)
  2. `cap_feats` [B, 256, 2560]:
     - Exact FP32 per-query slot mean `cap_mean [256, 2560]` (99.989% energy anchor)
     - Optional `--cap-skip` (ships FP32 `cap_mean` only, optionally letting `direct_net`
       compensate inside `context_refiner` via `--refiner-pred-cap mean`)
     - Or 256-query `QueryResampler` (`cross_rope=False` + sinusoidal ctx pos, per-slot+channel
       `cap_std [256, 2560]`, flexible `cap_input` including `refined_plus_xn_slice`) supervised
       with centered `cap_embedder` + full 2-layer `context_refiner` J-Space loss (FP32 outside autocast)

Usage (set PYTHONPATH to your ComfyUI checkout when extracting targets):
    PYTHONPATH=/path/to/ComfyUI python tools/calibrate_ming.py \\
        --server-url http://127.0.0.1:8010 \\
        --prompts-json /path/to/ming_prompts.json \\
        --dit-model /path/to/ming_dit_refiner.safetensors \\
        --ridge-mode multi_block \\
        --rank 1024 \\
        --seq-input base_plus_emb \\
        --dit-loss-mode full_refiner \\
        --out-dir ./adapters/ming-image-0.2 \\
        --out-prefix unicond-ming02-v1
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
import random
import re
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import encoder  # noqa: E402
import seq_connector  # noqa: E402
from tools.ridge_math import (  # noqa: E402
    compute_gram,
    dit_reader_token_loss,
    eval_dit_reader,
    eval_masked,
    eval_std_r2,
    factorize_low_rank_w,
    fit_multi_block_ridge,
    fit_two_block_ridge,
    load_dit_reader,
    ming_refiner_cap_loss,
    ming_refiner_direct_loss,
    solve_block_ridge,
    solve_dual_multi_block_ridge,
    solve_multi_block_ridge,
)

MING_PREFIX_STR = (
    "<role>SYSTEM</role>\u4f60\u662f\u4e00\u4e2a\u53cb\u597d\u7684AI\u52a9\u624b\u3002"
    "\n\ndetailed thinking off<|role_end|><role>HUMAN</role>"
)
MING_SUFFIX_STR = "<|role_end|><role>ASSISTANT</role>"
_CAPS_RE = re.compile(r"[A-Z]{2,}|[0-9]|[\$\u20ac\u00a3\u00a5%\u00b0\u00b7\u2022]")
_CJK_OPEN_TO_CLOSE = {
    "\u201c": "\u201d",  # “ ”
    "\u2018": "\u2019",  # ‘ ’
    "\u300c": "\u300d",  # 「 」
    "\u300e": "\u300f",  # 『 』
    "\u300a": "\u300b",  # 《 》
    "\u3010": "\u3011",  # 【 】
}
_CJK_CLOSERS = frozenset(_CJK_OPEN_TO_CLOSE.values())


def compute_typography_mask(tok_texts):
    """Return bool tensor [L] marking quoted EN/ZH text and ALL-CAPS/alphanumeric design tokens."""
    L = len(tok_texts)
    mask = torch.zeros(L, dtype=torch.bool)
    in_double = False
    in_single = False
    cjk_stack = []
    for i, t in enumerate(tok_texts):
        if t.startswith("<") and t.endswith(">"):
            continue
        dq = t.count('"')
        sq = 0
        if "'" in t and not re.search(r"[a-z]'[a-z]", t):
            sq = t.count("'")
        was_in = in_double or in_single or bool(cjk_stack)
        if dq % 2 == 1:
            in_double = not in_double
        if sq % 2 == 1:
            in_single = not in_single
        had_cjk_quote = False
        for ch in t:
            if ch in _CJK_OPEN_TO_CLOSE:
                cjk_stack.append(_CJK_OPEN_TO_CLOSE[ch])
                had_cjk_quote = True
            elif ch in _CJK_CLOSERS:
                had_cjk_quote = True
                if cjk_stack and cjk_stack[-1] == ch:
                    cjk_stack.pop()
                elif ch in cjk_stack:
                    cjk_stack.remove(ch)
        if (
            was_in
            or in_double
            or in_single
            or bool(cjk_stack)
            or dq > 0
            or sq > 0
            or had_cjk_quote
            or bool(_CAPS_RE.search(t))
        ):
            mask[i] = True
    return mask


class _ModelEMA:
    """Lightweight FP32 Exponential Moving Average tracker for connector / resampler weights."""

    def __init__(self, model, decay=0.995):
        self.decay = float(decay)
        self.steps = 0
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        d = min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))
        for k, v in model.state_dict().items():
            if k in self.shadow and v.is_floating_point():
                self.shadow[k].lerp_(v.detach().float(), 1.0 - d)
            else:
                self.shadow[k] = v.detach().clone()

    def apply_to(self, model):
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        state = {k: self.shadow[k].to(dtype=v.dtype, device=v.device) for k, v in model.state_dict().items()}
        model.load_state_dict(state, strict=True)
        return backup

    def restore(self, model, backup):
        model.load_state_dict(backup, strict=True)


def _length_bucketed_batches(lengths, batch_size, rng, bucket_mult=16):
    """Group similarly-sized sequences with random jitter to minimize padding waste."""
    n = len(lengths)
    order = list(range(n))
    rng.shuffle(order)
    chunk = max(batch_size, batch_size * bucket_mult)
    batches = []
    for c0 in range(0, n, chunk):
        pool = order[c0 : c0 + chunk]
        pool.sort(key=lambda idx: lengths[idx] + rng.uniform(-3.0, 3.0))
        for b0 in range(0, len(pool), batch_size):
            batches.append(pool[b0 : b0 + batch_size])
    rng.shuffle(batches)
    return batches


def _fetch_layers_chunked(url, parts, layers, max_per_call=8):
    """Fetch hidden states across any number of layers, splitting into <= max_per_call chunks."""
    if len(layers) <= max_per_call:
        return encoder.fetch_hidden_states(url, parts, layers=layers)
    metas = []
    hs = []
    for i in range(0, len(layers), max_per_call):
        m, h = encoder.fetch_hidden_states(url, parts, layers=layers[i : i + max_per_call])
        metas.append(m)
        hs.append(h)
    return metas[0], torch.cat(hs, dim=-1)


def extract_ming_targets(te_name, prompts):
    """Load Ming Image Ling-mini-2.0 TE once and extract (prefix_out, empty_*_out, targets, info)."""
    import comfy.model_management as mm
    import comfy.sd
    import folder_paths
    from tokenizers import Tokenizer

    path = te_name if os.path.isfile(te_name) else folder_paths.get_full_path_or_raise("text_encoders", te_name)
    with safe_open(path, framework="pt", device="cpu") as f:
        raw_tok_json = f.get_tensor("tokenizer_json").numpy().tobytes().decode("utf-8")
    raw_tok = Tokenizer.from_str(raw_tok_json)
    ming_tok = encoder._MingByteLevelTokenizer(raw_tok)
    prefix_ids = raw_tok.encode(MING_PREFIX_STR, add_special_tokens=False).ids
    suffix_ids = raw_tok.encode(MING_SUFFIX_STR, add_special_tokens=False).ids
    L_prefix = len(prefix_ids)
    L_suffix = len(suffix_ids)

    print(f"[MING-TE] Loading {os.path.basename(path)} ...", flush=True)
    t0 = time.perf_counter()
    clip = comfy.sd.load_clip(
        ckpt_paths=[path],
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
        clip_type=comfy.sd.CLIPType.LUMINA2,
    )
    mm.load_models_gpu([clip.patcher])
    print(f"[MING-TE] Loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    ming_enc = clip.cond_stage_model.ming_image.transformer
    captured = {}

    def _hook_proj_in(_mod, args, _out):
        captured["pre_conn"] = args[0].detach().cpu().to(torch.float16)

    handle = ming_enc.proj_in.register_forward_hook(_hook_proj_in)
    targets = []
    prefix_ref = None
    max_prefix_diff = 0.0
    empty_cap_out = None
    empty_direct_out = None
    t1 = time.perf_counter()
    try:
        with torch.no_grad():
            # Always capture exact native empty-prompt "" outputs for 0 ms bit-exact CFG uncond
            empty_toks = clip.tokenize("")
            empty_out = clip.encode_from_tokens(empty_toks, return_dict=True)
            empty_cap_out = empty_out["cond"][0].detach().cpu().float().contiguous()
            empty_direct_out = empty_out["direct_context"][0].detach().cpu().float().contiguous()
            prefix_ref = empty_direct_out[:L_prefix].clone()
            print(
                f"[MING-TE] Captured exact empty '' uncond: direct={tuple(empty_direct_out.shape)} "
                f"cap={tuple(empty_cap_out.shape)}",
                flush=True,
            )

            for idx, raw_prompt in enumerate(prompts):
                prompt = str(raw_prompt).strip()
                if not prompt:
                    continue
                tokens = clip.tokenize(prompt)
                tok_list = tokens["ming_image"][0]
                out_dict = clip.encode_from_tokens(tokens, return_dict=True)
                cap_feats = out_dict["cond"][0].detach().cpu().float()
                direct = out_dict["direct_context"][0].detach().cpu().float()
                pre_conn = captured["pre_conn"][0]

                diff = float((direct[:L_prefix] - prefix_ref).abs().max().item())
                max_prefix_diff = max(max_prefix_diff, diff)

                full_ids = [t[0] for t in tok_list if isinstance(t[0], int)]
                L_direct = direct.shape[0]
                direct_ids = full_ids[:L_direct]
                if direct_ids[:L_prefix] != prefix_ids or direct_ids[-L_suffix:] != suffix_ids:
                    continue
                user_ids = direct_ids[L_prefix:-L_suffix]
                var_ids = direct_ids[L_prefix:]
                user_blens = encoder.target_token_byte_lens(ming_tok, user_ids)
                var_texts = [raw_tok.decode([tid], skip_special_tokens=False) for tid in var_ids]
                # Store Ming targets in FP16 (max ~996 << 65504): 64x lower MSE on cap_feats delta vs BF16!
                targets.append({
                    "prompt": prompt,
                    "prompt_idx": idx,
                    "y_direct": direct[L_prefix:].to(torch.float16).contiguous(),
                    "pre_conn": pre_conn.contiguous(),
                    "cap_feats": cap_feats.to(torch.float16).contiguous(),
                    "user_ids": user_ids,
                    "suffix_ids": suffix_ids,
                    "var_ids": var_ids,
                    "user_blens": user_blens,
                    "var_texts": var_texts,
                })
                if (idx + 1) % 200 == 0 or idx == 0:
                    print(
                        f"  [MING-TE] {idx + 1}/{len(prompts)} kept={len(targets)} "
                        f"({time.perf_counter() - t1:.1f}s) max_prefix_diff={max_prefix_diff:.6f}",
                        flush=True,
                    )
    finally:
        handle.remove()
        del clip
        mm.unload_all_models()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    info = {
        "L_prefix": L_prefix,
        "L_suffix": L_suffix,
        "prefix_ids": prefix_ids,
        "suffix_ids": suffix_ids,
        "prefix_out": prefix_ref.contiguous(),
        "empty_cap_out": empty_cap_out.contiguous(),
        "empty_direct_out": empty_direct_out.contiguous(),
        "max_prefix_diff": max_prefix_diff,
    }
    return targets, info


def collect_ming_multilayer(server_url, layers, targets, te_name, workers=4, n_to_1="last"):
    """Fetch source hidden states from server and align byte-spans to BailingMoeV2 + embed_tokens."""
    te_path = encoder._resolve_text_encoder_path(te_name)
    with safe_open(te_path, framework="pt", device="cpu") as f:
        emb_weight = f.get_tensor("thinker.embed_tokens.weight").float()

    t0 = time.perf_counter()
    mismatches = [0]

    def fetch_one(item):
        parts = encoder.build_parts(item["prompt"])
        meta, h_full = _fetch_layers_chunked(server_url, parts, layers)
        raw_seq = h_full.shape[1]
        tok_texts = meta.get("token_texts") or []
        tok_blens = meta.get("token_byte_lens")
        start, end = encoder.find_user_span(tok_texts, raw_seq)
        h_user = h_full[0, start:end]
        src_blens = (
            tok_blens[start:end]
            if (isinstance(tok_blens, list) and len(tok_blens) == raw_seq)
            else [len(t.encode("utf-8")) for t in tok_texts[start:end]]
        )
        if sum(src_blens) != sum(item["user_blens"]):
            mismatches[0] += 1
        u_h, sp_u, sl_u, non1_u = encoder.unpack_by_spans_with_info(
            h_user, src_blens, item["user_blens"], n_to_1=n_to_1
        )
        tail_end = raw_seq
        for k in range(end, raw_seq):
            if tok_texts[k] == "<think>":
                tail_end = k
                break
        n_suf = len(item["suffix_ids"])
        tail_idx = (tail_end - 1) if tail_end > end else (raw_seq - 1)
        h_tail = h_full[0, tail_idx : tail_idx + 1]
        h_main = torch.cat([u_h, h_tail.expand(n_suf, -1)], dim=0)
        emb = emb_weight[torch.tensor(item["var_ids"], dtype=torch.long)]
        x_full = torch.cat([h_main, emb], dim=-1).to(torch.bfloat16).contiguous()

        sp = torch.cat([sp_u, torch.zeros(n_suf, dtype=torch.long)], dim=0).to(torch.uint8)
        sl = torch.cat([sl_u, torch.zeros(n_suf, dtype=torch.long)], dim=0).to(torch.uint8)
        non1 = torch.cat([non1_u, torch.zeros(n_suf, dtype=torch.bool)], dim=0)
        is_suffix = torch.zeros(len(item["var_ids"]), dtype=torch.bool)
        if n_suf > 0:
            is_suffix[-n_suf:] = True
        typo = compute_typography_mask(item["var_texts"])
        if n_suf > 0:
            typo[-n_suf:] = False
        return {
            "prompt": item["prompt"],
            "prompt_idx": item["prompt_idx"],
            "x": x_full,
            "y_direct": item["y_direct"],
            "pre_conn": item["pre_conn"],
            "cap_feats": item["cap_feats"],
            "typo": typo,
            "is_suffix": is_suffix,
            "split_pos": sp,
            "split_len": sl,
            "non_1to1": non1,
            "var_texts": item["var_texts"],
        }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        seqs = list(ex.map(fetch_one, targets))
    print(
        f"[NINFER] Collected {len(seqs)} aligned Ming sequences in {time.perf_counter() - t0:.1f}s "
        f"(byte_mismatches={mismatches[0]})",
        flush=True,
    )
    return seqs


def _backfill_is_suffix(seqs, suffix_ids):
    """Ensure every cached sequence carries a boolean `is_suffix` mask (backfilling older caches safely)."""
    n_suf = len(suffix_ids) if suffix_ids is not None else 0
    n_bf = 0
    for s in seqs:
        if "is_suffix" not in s:
            L_seq = int(s["y_direct"].shape[0])
            sf = torch.zeros(L_seq, dtype=torch.bool)
            if n_suf > 0 and L_seq > 0:
                sf[-min(n_suf, L_seq) :] = True
            s["is_suffix"] = sf
            n_bf += 1
    return n_bf


def _oof_cache_matches(ob, layers, ridge_mode, rank, n_tr, svd_gram_key):
    """Validate whether a cached Ridge+OOF bundle matches the requested configuration."""
    ob_svd_gram = ob.get("svd_gram")
    if ob_svd_gram is None:
        ob_svd_gram = "none" if int(ob.get("rank", 0)) == 0 else "l0_qkv"
    return (
        list(ob.get("layers", [])) == list(layers)
        and ob.get("ridge_mode") == ridge_mode
        and int(ob.get("rank", -1)) == int(rank)
        and int(ob.get("n_tr", -1)) == int(n_tr)
        and ob_svd_gram == svd_gram_key
    )


def _subset_cached_layers(seqs, cached_layers, select_layers, emb_dim=2048):
    """Slice cached `seq['x']` to a subset of `cached_layers` (preserving trailing `embed_tokens`)."""
    if not select_layers or list(select_layers) == list(cached_layers):
        return seqs, list(cached_layers)
    x_dim = int(seqs[0]["x"].shape[-1])
    layer_dim = (x_dim - emb_dim) // len(cached_layers)
    if layer_dim * len(cached_layers) + emb_dim != x_dim:
        raise ValueError(
            f"Cannot infer layer_dim from x_dim={x_dim}, n_layers={len(cached_layers)}, emb_dim={emb_dim}"
        )
    idx_map = {int(l): i for i, l in enumerate(cached_layers)}
    slices = []
    for l in select_layers:
        if int(l) not in idx_map:
            raise ValueError(f"Requested layer {l} not in cached layers {cached_layers}")
        pos = idx_map[int(l)]
        slices.append(slice(pos * layer_dim, (pos + 1) * layer_dim))
    out = []
    for s in seqs:
        x = s["x"]
        parts = [x[:, sl] for sl in slices]
        if emb_dim > 0:
            parts.append(x[:, -emb_dim:])
        ns = dict(s)
        ns["x"] = torch.cat(parts, dim=-1).contiguous()
        out.append(ns)
    print(f"[CACHE] Subselected layers {list(select_layers)} from {list(cached_layers)} (d_in={out[0]['x'].shape[-1]})", flush=True)
    return out, list(select_layers)


def fit_ming_ridge(
    tr_seqs,
    te_seqs,
    block_sizes,
    ridge_mode="multi_block",
    dit_reader=None,
    val_frac=0.10,
    device="cuda",
):
    """Fit Two-Block or Per-Layer Multi-Block Ridge with leak-free inner validation lambda tuning."""
    d_in = int(tr_seqs[0]["x"].shape[-1])
    has_emb = len(block_sizes) >= 2 and block_sizes[-1] != block_sizes[0]
    d_main = sum(block_sizes[:-1]) if has_emb else d_in

    Xte = torch.cat([s["x"] for s in te_seqs], 0)
    Yte = torch.cat([s["y_direct"] for s in te_seqs], 0)
    Tte = torch.cat([s["typo"] for s in te_seqs], 0)

    use_inner_val = (len(tr_seqs) >= 50) and (val_frac > 0.0)
    if use_inner_val:
        n_val = max(16, int(round(len(tr_seqs) * val_frac)))
        fit_seqs = tr_seqs[:-n_val]
        val_seqs = tr_seqs[-n_val:]
        X_fit = torch.cat([s["x"] for s in fit_seqs], 0)
        Y_fit = torch.cat([s["y_direct"] for s in fit_seqs], 0)
        X_val = torch.cat([s["x"] for s in val_seqs], 0)
        Y_val = torch.cat([s["y_direct"] for s in val_seqs], 0)
        T_val = torch.cat([s["typo"] for s in val_seqs], 0)
    else:
        X_fit = torch.cat([s["x"] for s in tr_seqs], 0)
        Y_fit = torch.cat([s["y_direct"] for s in tr_seqs], 0)
        X_val = Y_val = T_val = None

    if ridge_mode == "multi_block":
        sel = fit_multi_block_ridge(
            X_fit,
            Y_fit,
            Xte,
            Yte,
            Tte,
            block_sizes=block_sizes,
            X_val=X_val,
            Y_val=Y_val,
            T_val=T_val,
            dit_reader=dit_reader,
            device=device,
            has_emb_tail=has_emb,
        )
        raw_lams = list(sel["block_lambdas"])
    else:
        sel = fit_two_block_ridge(
            X_fit,
            Y_fit,
            X_val if use_inner_val else Xte,
            Y_val if use_inner_val else Yte,
            T_val if use_inner_val else Tte,
            d_main=d_main,
            device=device,
            lam_mains=(3000.0, 10000.0, 30000.0, 100000.0),
            lam_embs=(300.0, 1000.0, 3000.0, 10000.0),
        )
        raw_lams = (
            [float(sel["lam_main"])] * (len(block_sizes) - 1) + [float(sel["lam_emb"])]
            if has_emb
            else [float(sel["lam_main"])] * len(block_sizes)
        )

    if use_inner_val:
        Xtr_full = torch.cat([s["x"] for s in tr_seqs], 0)
        Ytr_full = torch.cat([s["y_direct"] for s in tr_seqs], 0)
        scale = float(Xtr_full.shape[0]) / float(max(1, X_fit.shape[0]))
        full_lams = [float(l) * scale for l in raw_lams]
        xtx, xty, m_in, s_in, m_out, s_out = compute_gram(Xtr_full, Ytr_full, device=device)
        W_full = solve_multi_block_ridge(xtx, xty, block_sizes, full_lams, device=device)
        mi_g, si_g = m_in.to(device), s_in.to(device)
        mo_g, so_g = m_out.to(device), s_out.to(device)
        Xte_n = ((Xte.float().to(device) - mi_g) / si_g).float()
        Yte_g = Yte.float().to(device)
        Tte_g = Tte.to(device)
        pred_te = (Xte_n @ W_full) * so_g + mo_g
        ac, ar, arel, _ = eval_masked(pred_te, Yte_g)
        tc, tr2, trel, tnorm = eval_masked(pred_te, Yte_g, Tte_g)
        lam_main_avg = sum(full_lams[:-1]) / max(1, len(full_lams) - 1) if has_emb else (sum(full_lams) / len(full_lams))
        lam_emb_val = full_lams[-1] if has_emb else 0.0
        ridge = {
            "W": W_full.cpu(),
            "block_sizes": list(block_sizes),
            "block_lambdas": full_lams,
            "lam_main": float(lam_main_avg),
            "lam_emb": float(lam_emb_val),
            "lambda": float(lam_main_avg),
            "cos": ac,
            "r2": ar,
            "rel": arel,
            "typo_cos": tc,
            "typo_r2": tr2,
            "typo_rel": trel,
            "typo_norm": tnorm,
            "mean_in": m_in,
            "std_in": s_in,
            "mean_out": m_out,
            "std_out": s_out,
        }
        lam_fmt = "[" + ", ".join(f"{v:.0f}" for v in full_lams) + "]"
        dit_s = ""
        if dit_reader is not None:
            dac, dar2 = eval_dit_reader(pred_te, Yte_g, dit_reader)[:2]
            dtc, dtr2 = eval_dit_reader(pred_te, Yte_g, dit_reader, mask=Tte_g)[:2]
            dit_s = f" | DiT ALL r2={dar2:+.4f} TYPO r2={dtr2:+.4f}"
        print(
            f"[RIDGE REFIT 100% tr] lams={lam_fmt} | ALL cos={ac:.4f} r2={ar:+.4f} | "
            f"TYPO cos={tc:.4f} r2={tr2:+.4f}{dit_s}",
            flush=True,
        )
        del xtx, xty, W_full, Xtr_full, Ytr_full
    else:
        ridge = dict(sel)
        ridge["block_sizes"] = list(block_sizes)
        ridge["block_lambdas"] = raw_lams

    del X_fit, Y_fit, Xte, Yte, Tte
    if X_val is not None:
        del X_val, Y_val, T_val
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ridge


def compute_oof_direct_bases(tr_seqs, te_seqs, ridge, n_folds=5, rank=0, dit_gram=None, device="cuda"):
    """5-fold OOF direct_context Ridge bases (with matching per-block lambdas & balanced low-rank SVD)."""
    t0 = time.perf_counter()
    block_sizes = list(ridge["block_sizes"])
    full_lams = list(ridge["block_lambdas"])
    fold_scale = float(n_folds - 1) / float(n_folds)
    fold_lams = [float(l) * fold_scale for l in full_lams]

    m_out_full = ridge["mean_out"].to(device)
    s_out_full = ridge["std_out"].to(device)
    n = len(tr_seqs)
    fsize = (n + n_folds - 1) // n_folds
    oof_bases = [None] * n

    for f in range(n_folds):
        v0, v1 = f * fsize, min(n, (f + 1) * fsize)
        trn_s = tr_seqs[:v0] + tr_seqs[v1:]
        Xtr = torch.cat([s["x"] for s in trn_s], 0)
        Ytr = torch.cat([s["y_direct"] for s in trn_s], 0)
        if Xtr.shape[0] < Xtr.shape[1]:
            W_f_cpu, m_in, s_in, m_out, s_out = solve_dual_multi_block_ridge(
                Xtr, Ytr, block_sizes, fold_lams, device=device
            )
            W_f = W_f_cpu.to(device)
            xtx = xty = None
        else:
            xtx, xty, m_in, s_in, m_out, s_out = compute_gram(Xtr, Ytr, device=device)
            W_f = solve_multi_block_ridge(xtx, xty, block_sizes, fold_lams, device=device)
        wu_f, wv_f = None, None
        if rank > 0:
            wu_f, wv_f, _ = factorize_low_rank_w(W_f, rank, std_out=s_out, dit_gram=dit_gram, device=device)
            wu_f, wv_f = wu_f.to(device), wv_f.to(device)
        mi_g, si_g = m_in.to(device), s_in.to(device)
        mo_g, so_g = m_out.to(device), s_out.to(device)
        with torch.no_grad():
            for off, s in enumerate(tr_seqs[v0:v1]):
                xn = (s["x"].float().to(device) - mi_g) / si_g
                yn_f = (xn @ wu_f) @ wv_f if wu_f is not None else (xn @ W_f)
                pred_raw = yn_f * so_g + mo_g
                oof_bases[v0 + off] = ((pred_raw - m_out_full) / s_out_full).to(torch.bfloat16).cpu()
        del Xtr, Ytr, xtx, xty, W_f, wu_f, wv_f
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    mi_g, si_g = ridge["mean_in"].to(device), ridge["std_in"].to(device)
    has_lr = "W_u" in ridge and "W_v" in ridge
    wu_g = ridge["W_u"].float().to(device) if has_lr else None
    wv_g = ridge["W_v"].float().to(device) if has_lr else None
    W_g = None if has_lr else ridge["W"].to(device)
    te_bases = []
    with torch.no_grad():
        for s in te_seqs:
            xn = (s["x"].float().to(device) - mi_g) / si_g
            bn = (xn @ wu_g) @ wv_g if has_lr else (xn @ W_g)
            te_bases.append(bn.to(torch.bfloat16).cpu())
    print(f"[OOF {n_folds}-fold] Computed in {time.perf_counter() - t0:.1f}s (rank={rank})", flush=True)
    return oof_bases, te_bases


@torch.no_grad()
def eval_joint_ming_refiner(
    refiner,
    te_seqs,
    pred_direct_list,
    pred_cap_tensor,
    prefix_out,
    ref_cap_mean=None,
    batch_size=16,
    device="cuda",
):
    """Exact end-to-end DiT-entry evaluation after passing `[cap || prefix || direct_var]` through
    Ming Image's frozen `cap_embedder + 2-layer context_refiner`."""
    if refiner is None:
        return {}
    pref_g = prefix_out.float().to(device)
    L_pref = pref_g.shape[0]
    L_cap = te_seqs[0]["cap_feats"].shape[0]
    dir_start = L_cap + L_pref

    p_var_all, t_var_all, m_typo_all = [], [], []
    p_cap_all, t_cap_all = [], []

    for i in range(0, len(te_seqs), batch_size):
        sub = te_seqs[i : i + batch_size]
        B = len(sub)
        Lm = max(s["y_direct"].shape[0] for s in sub)
        D = sub[0]["y_direct"].shape[1]
        p_dir = torch.zeros(B, Lm, D, dtype=torch.float32, device=device)
        t_dir = torch.zeros(B, Lm, D, dtype=torch.float32, device=device)
        vm = torch.zeros(B, Lm, dtype=torch.bool, device=device)
        tp = torch.zeros(B, Lm, dtype=torch.bool, device=device)
        gt_cap = torch.stack([s["cap_feats"].float() for s in sub], 0).to(device)
        pr_cap = pred_cap_tensor[i : i + B].float().to(device)
        for bi, s in enumerate(sub):
            L = s["y_direct"].shape[0]
            p_dir[bi, :L] = pred_direct_list[i + bi].float().to(device)
            t_dir[bi, :L] = s["y_direct"].float().to(device)
            vm[bi, :L] = True
            tp[bi, :L] = s["typo"].to(device)
        pref_b = pref_g.unsqueeze(0).expand(B, -1, -1)
        full_vm = torch.cat([torch.ones((B, dir_start), dtype=torch.bool, device=device), vm], dim=1)
        ref_p = refiner.forward_joint(pr_cap, torch.cat([pref_b, p_dir], dim=1), valid_mask=full_vm)
        ref_t = refiner.forward_joint(gt_cap, torch.cat([pref_b, t_dir], dim=1), valid_mask=full_vm)
        p_var_all.append(ref_p[:, dir_start:][vm].cpu())
        t_var_all.append(ref_t[:, dir_start:][vm].cpu())
        m_typo_all.append(tp[vm].cpu())
        p_cap_all.append(ref_p[:, :L_cap].cpu())
        t_cap_all.append(ref_t[:, :L_cap].cpu())

    Pv, Tv, Mv = torch.cat(p_var_all, 0), torch.cat(t_var_all, 0), torch.cat(m_typo_all, 0)
    ac, ar2, _, _ = eval_masked(Pv, Tv)
    tc, tr2, _, _ = eval_masked(Pv, Tv, Mv)
    Pc, Tc = torch.cat(p_cap_all, 0), torch.cat(t_cap_all, 0)
    if ref_cap_mean is not None:
        rm = ref_cap_mean.cpu()
        dp_c, dt_c = Pc - rm, Tc - rm
    else:
        rm = Tc.mean(dim=0, keepdim=True)
        dp_c, dt_c = Pc - rm, Tc - rm
    cap_r2 = 1.0 - float(((dp_c - dt_c).pow(2).sum() / dt_c.pow(2).sum().clamp(min=1e-6)).item())
    cap_cos = F.cosine_similarity(dp_c.reshape(-1, dp_c.shape[-1]), dt_c.reshape(-1, dt_c.shape[-1]), dim=-1).mean().item()
    return {
        "refiner_all_cos": ac,
        "refiner_all_r2": ar2,
        "refiner_typo_cos": tc,
        "refiner_typo_r2": tr2,
        "refiner_cap_q_r2": cap_r2,
        "refiner_cap_q_cos": cap_cos,
    }


@torch.no_grad()
def _compute_refiner_means(refiner, tr_seqs, prefix_out, sample_n=256, device="cuda"):
    """Estimate FP32 per-slot `cap`/`prefix` means and global `direct_var` mean after 2L `context_refiner`.

    Returns `(ref_cap_mean [1, L_cap, D], ref_pref_mean [1, L_pref, D], ref_dir_mean [1, D])` on `device`.
    """
    pref_g = prefix_out.float().to(device)
    n_q = int(tr_seqs[0]["cap_feats"].shape[0])
    L_pref = int(pref_g.shape[0])
    dir_start = n_q + L_pref
    n_sub = min(len(tr_seqs), int(sample_n))
    step = max(1, len(tr_seqs) // max(1, n_sub))
    idxs = list(range(0, len(tr_seqs), step))[:n_sub]

    cap_acc = None
    pref_acc = None
    dir_acc = None
    dir_cnt = 0
    for i in range(0, len(idxs), 16):
        sub = idxs[i : i + 16]
        B_s = len(sub)
        Lm = max(tr_seqs[k]["y_direct"].shape[0] for k in sub)
        D_dir = tr_seqs[sub[0]]["y_direct"].shape[1]
        dir_b = torch.zeros(B_s, Lm, D_dir, dtype=torch.float32, device=device)
        vm_b = torch.zeros(B_s, Lm, dtype=torch.bool, device=device)
        for bi, k in enumerate(sub):
            L = tr_seqs[k]["y_direct"].shape[0]
            dir_b[bi, :L] = tr_seqs[k]["y_direct"].float().to(device)
            vm_b[bi, :L] = True
        pref_b = pref_g.unsqueeze(0).expand(B_s, -1, -1)
        full_vm = torch.cat([torch.ones((B_s, dir_start), dtype=torch.bool, device=device), vm_b], dim=1)
        cap_b = torch.stack([tr_seqs[k]["cap_feats"].float() for k in sub], 0).to(device)
        rf = refiner.forward_joint(cap_b, torch.cat([pref_b, dir_b], dim=1), valid_mask=full_vm)
        c_sum = rf[:, :n_q].sum(0, keepdim=True)
        p_sum = rf[:, n_q:dir_start].sum(0, keepdim=True)
        d_tok = rf[:, dir_start:][vm_b]
        d_sum = d_tok.sum(0, keepdim=True)
        cap_acc = c_sum if cap_acc is None else (cap_acc + c_sum)
        pref_acc = p_sum if pref_acc is None else (pref_acc + p_sum)
        dir_acc = d_sum if dir_acc is None else (dir_acc + d_sum)
        dir_cnt += int(d_tok.shape[0])
    denom_b = float(max(1, len(idxs)))
    denom_t = float(max(1, dir_cnt))
    return (cap_acc / denom_b).float(), (pref_acc / denom_b).float(), (dir_acc / denom_t).float()


def train_direct_seq_connector(
    tr_seqs,
    te_seqs,
    oof_bases,
    te_bases,
    ridge,
    prefix_out,
    cap_mean=None,
    seq_input="base_plus_emb",
    emb_dim=2048,
    d_model=1024,
    n_layers=4,
    n_heads=0,
    ffn_mult=2,
    conv_kernel=5,
    dropout=0.12,
    weight_decay=0.03,
    qk_norm=True,
    norm_type="rms",
    layerscale_init=0.1,
    epochs=56,
    batch_size=24,
    lr=2.5e-4,
    ema_decay=0.995,
    length_bucket=True,
    typo_weight=3.0,
    split_typo_weight=3.5,
    suffix_weight=2.5,
    dit_loss_mode="full_refiner",
    dit_reader=None,
    refiner=None,
    dit_loss_weight=0.08,
    refiner_pred_cap="mean",
    refiner_cap_cross_weight=0.12,
    refiner_center_direct=True,
    device="cuda",
):
    """Train BidirectionalSeqConnector on OOF direct_context bases with full 2L context_refiner J-Space loss."""
    d_out = ridge["mean_out"].shape[0]
    m_out = ridge["mean_out"].to(device)
    s_out = ridge["std_out"].to(device)
    use_emb = seq_input == "base_plus_emb" and emb_dim > 0
    d_seq_in = (d_out + emb_dim) if use_emb else d_out
    emb_m_in = ridge["mean_in"][-emb_dim:].float() if use_emb else None
    emb_s_in = ridge["std_in"][-emb_dim:].float() if use_emb else None

    if n_heads <= 0:
        n_heads = max(1, int(d_model) // 64)

    use_full_refiner = (dit_loss_mode == "full_refiner") and (refiner is not None) and (float(dit_loss_weight) > 0.0)
    use_l0_dit = (dit_loss_mode == "layer0_qkv") and (dit_reader is not None) and (float(dit_loss_weight) > 0.0)
    pref_g = prefix_out.float().to(device)
    cap_mean_g = cap_mean.float().to(device) if cap_mean is not None else None
    if cap_mean_g is not None and cap_mean_g.dim() == 2:
        cap_mean_g = cap_mean_g.unsqueeze(0)

    ref_cap_mean_g = ref_pref_mean_g = ref_dir_mean_g = None
    if use_full_refiner and refiner_center_direct:
        ref_cap_mean_g, ref_pref_mean_g, ref_dir_mean_g = _compute_refiner_means(
            refiner, tr_seqs, prefix_out, sample_n=256, device=device
        )

    net = seq_connector.BidirectionalSeqConnector(
        d_in=d_seq_in,
        d_out=d_out,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        ffn_mult=ffn_mult,
        conv_kernel=conv_kernel,
        dropout=dropout,
        use_split_emb=True,
        qk_norm=qk_norm,
        norm_type=norm_type,
        layerscale_init=layerscale_init,
    ).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    print(
        f"[DIRECT-SEQ] Params={n_params/1e6:.1f}M ({d_seq_in} -> d={d_model} x {n_layers}L h={n_heads} -> {d_out}) | "
        f"seq_input={seq_input} qk_norm={qk_norm} norm={norm_type} ls={layerscale_init} ema={ema_decay} | "
        f"dit_mode={dit_loss_mode} dit_lw={dit_loss_weight} pred_cap={refiner_pred_cap} center_ref={bool(ref_dir_mean_g is not None)}",
        flush=True,
    )

    ema = _ModelEMA(net, decay=ema_decay) if float(ema_decay) > 0.0 else None
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    warmup = min(4, max(1, epochs // 10))

    def lr_lambda(ep):
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / max(1.0, float(epochs - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    def make_batch(seqs, bases, idxs, need_cap=False):
        B = len(idxs)
        Lm = max(seqs[k]["y_direct"].shape[0] for k in idxs)
        Base = torch.zeros(B, Lm, d_out, dtype=torch.bfloat16)
        Sin = torch.zeros(B, Lm, d_seq_in, dtype=torch.bfloat16) if use_emb else None
        Y = torch.zeros(B, Lm, d_out, dtype=torch.bfloat16)
        vm = torch.zeros(B, Lm, dtype=torch.bool)
        tp = torch.zeros(B, Lm, dtype=torch.bool)
        n1 = torch.zeros(B, Lm, dtype=torch.bool)
        sf = torch.zeros(B, Lm, dtype=torch.bool)
        sp = torch.zeros(B, Lm, dtype=torch.long)
        sl = torch.zeros(B, Lm, dtype=torch.long)
        for i, k in enumerate(idxs):
            L = seqs[k]["y_direct"].shape[0]
            Base[i, :L] = bases[k]
            if use_emb:
                emb_n = ((seqs[k]["x"][:, -emb_dim:].float() - emb_m_in) / emb_s_in).to(torch.bfloat16)
                Sin[i, :L, :d_out] = bases[k]
                Sin[i, :L, d_out:] = emb_n
            Y[i, :L] = seqs[k]["y_direct"]
            vm[i, :L] = True
            tp[i, :L] = seqs[k]["typo"]
            if "non_1to1" in seqs[k]:
                n1[i, :L] = seqs[k]["non_1to1"]
            if "is_suffix" in seqs[k]:
                sf[i, :L] = seqs[k]["is_suffix"]
            sp[i, :L] = seqs[k]["split_pos"].long()
            sl[i, :L] = seqs[k]["split_len"].long()
        cap_b = (
            torch.stack([seqs[k]["cap_feats"].float() for k in idxs], 0).to(device, non_blocking=True)
            if need_cap
            else None
        )
        return (
            Base.to(device, non_blocking=True),
            (Sin.to(device, non_blocking=True) if use_emb else None),
            Y.to(device, non_blocking=True),
            vm.to(device, non_blocking=True),
            tp.to(device, non_blocking=True),
            n1.to(device, non_blocking=True),
            sf.to(device, non_blocking=True),
            sp.to(device, non_blocking=True),
            sl.to(device, non_blocking=True),
            cap_b,
        )

    use_amp = str(device).startswith("cuda") and torch.cuda.is_available()

    def evaluate():
        net.eval()
        ps, ts, tm, n1m, sfm = [], [], [], [], []
        pred_list = []
        with torch.no_grad():
            for i in range(0, len(te_seqs), batch_size):
                idxs = list(range(i, min(len(te_seqs), i + batch_size)))
                Base, Sin, Y, vm, tp, n1, sf, sp, sl, _ = make_batch(te_seqs, te_bases, idxs, need_cap=False)
                s_in = Sin if use_emb else Base
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    delta = net(s_in if use_amp else s_in.float(), valid_mask=vm, split_pos=sp, split_len=sl)
                pred = (Base.float() + delta.float()) * s_out + m_out
                for bi, k in enumerate(idxs):
                    L = te_seqs[k]["y_direct"].shape[0]
                    pred_list.append(pred[bi, :L].cpu())
                ps.append(pred[vm])
                ts.append(Y.float()[vm])
                tm.append(tp[vm])
                n1m.append(n1[vm])
                sfm.append(sf[vm])
        P, T, M, N1, SF = torch.cat(ps, 0), torch.cat(ts, 0), torch.cat(tm, 0), torch.cat(n1m, 0), torch.cat(sfm, 0)
        ac, ar2, _, _ = eval_masked(P, T)
        tc, tr2, _, _ = eval_masked(P, T, M)
        stc, str2, _, _ = eval_masked(P, T, M & N1)
        sfc, sfr2, _, _ = eval_masked(P, T, SF)
        dac, dar2 = eval_dit_reader(P, T, dit_reader)[:2] if dit_reader is not None else (0.0, 0.0)
        dtc, dtr2 = eval_dit_reader(P, T, dit_reader, mask=M)[:2] if dit_reader is not None else (0.0, 0.0)
        st = {
            "all_cos": ac,
            "all_r2": ar2,
            "typo_cos": tc,
            "typo_r2": tr2,
            "split_typo_cos": stc,
            "split_typo_r2": str2,
            "suffix_cos": sfc,
            "suffix_r2": sfr2,
            "dit_all_r2": dar2,
            "dit_typo_cos": dtc,
            "dit_typo_r2": dtr2,
            "refiner_all_r2": 0.0,
            "refiner_typo_cos": 0.0,
            "refiner_typo_r2": 0.0,
        }
        if refiner is not None:
            if refiner_pred_cap == "mean" and cap_mean_g is not None:
                pr_cap = cap_mean_g.expand(len(te_seqs), -1, -1).cpu()
            else:
                pr_cap = torch.stack([s["cap_feats"].float() for s in te_seqs], 0)
            rj = eval_joint_ming_refiner(refiner, te_seqs, pred_list, pr_cap, pref_g, batch_size=batch_size, device=device)
            st["refiner_all_r2"] = rj["refiner_all_r2"]
            st["refiner_typo_cos"] = rj["refiner_typo_cos"]
            st["refiner_typo_r2"] = rj["refiner_typo_r2"]
        return st

    def score_fn(st):
        base = 0.45 * st["all_cos"] + 0.55 * st["typo_cos"]
        if refiner is not None and (use_full_refiner or st["refiner_typo_r2"] != 0.0):
            return 0.45 * base + 0.55 * (0.35 * st["refiner_all_r2"] + 0.65 * st["refiner_typo_r2"])
        if dit_reader is not None and use_l0_dit:
            return 0.70 * base + 0.30 * st["dit_typo_r2"]
        return base

    best_st = evaluate()
    best_sc = score_fn(best_st)
    best_state = None
    best_src = "init"
    rng = random.Random(42)
    tr_lens = [s["y_direct"].shape[0] for s in tr_seqs]
    t0 = time.perf_counter()

    for ep in range(epochs):
        net.train()
        if length_bucket:
            batches = _length_bucketed_batches(tr_lens, batch_size, rng)
        else:
            order = list(range(len(tr_seqs)))
            rng.shuffle(order)
            batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]

        for b_idxs in batches:
            Base, Sin, Y, vm, tp, n1, sf, sp, sl, gt_cap = make_batch(
                tr_seqs, oof_bases, b_idxs, need_cap=use_full_refiner
            )
            s_in = Sin if use_emb else Base
            yt = Y.float()
            yn_t = (yt - m_out) / s_out
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                delta = net(s_in if use_amp else s_in.float(), valid_mask=vm, split_pos=sp, split_len=sl)
            # Compute predictions, token losses, and DiT J-Space losses strictly in FP32 outside autocast
            pn = Base.float() + delta.float()
            pred = pn * s_out + m_out
            t_v, n1_v, sf_v = tp[vm], n1[vm], sf[vm]
            w = torch.ones_like(pn[vm, 0])
            w = torch.where(sf_v, float(suffix_weight), w)
            w = torch.where(t_v & ~n1_v, float(typo_weight), w)
            w = torch.where(t_v & n1_v, float(split_typo_weight), w)
            w = w / w.mean().clamp(min=1e-6)
            tl = F.smooth_l1_loss(pn[vm], yn_t[vm], reduction="none", beta=1.5).mean(-1)
            tl = tl + (1.0 - F.cosine_similarity(pred[vm], yt[vm], dim=-1))
            tl = tl + 0.35 * ((pred[vm] - yt[vm]).norm(dim=-1) / yt[vm].norm(dim=-1).clamp(min=1e-6))
            if use_l0_dit:
                tl = tl + float(dit_loss_weight) * dit_reader_token_loss(pred[vm], yt[vm], dit_reader)
            loss = (w * tl).mean()

            if use_full_refiner:
                B_cur = pred.shape[0]
                if refiner_pred_cap == "mean" and cap_mean_g is not None:
                    # Supervise refiner(cap_mean, pred_direct) against refiner(gt_cap, gt_direct)!
                    L_cap = gt_cap.shape[1]
                    L_pref = pref_g.shape[0]
                    dir_start = L_cap + L_pref
                    pref_b = pref_g.unsqueeze(0).expand(B_cur, -1, -1)
                    full_vm = torch.cat(
                        [torch.ones((B_cur, dir_start), dtype=torch.bool, device=device), vm], dim=1
                    )
                    with torch.no_grad():
                        ref_gt = refiner.forward_joint(
                            gt_cap.float(), torch.cat([pref_b, yt], dim=1), valid_mask=full_vm
                        )
                    pred_cap_b = cap_mean_g.expand(B_cur, -1, -1)
                    ref_loss = ming_refiner_direct_loss(
                        refiner,
                        pred,
                        yt,
                        pred_cap_b,
                        pref_g,
                        vm,
                        tp,
                        typo_weight=typo_weight,
                        cap_cross_weight=refiner_cap_cross_weight,
                        ref_gt=ref_gt,
                        token_weights=w,
                        ref_dir_mean=ref_dir_mean_g,
                        ref_cap_mean=ref_cap_mean_g,
                        ref_pref_mean=ref_pref_mean_g,
                    )
                else:
                    ref_loss = ming_refiner_direct_loss(
                        refiner,
                        pred,
                        yt,
                        gt_cap,
                        pref_g,
                        vm,
                        tp,
                        typo_weight=typo_weight,
                        cap_cross_weight=refiner_cap_cross_weight,
                        token_weights=w,
                        ref_dir_mean=ref_dir_mean_g,
                        ref_cap_mean=ref_cap_mean_g,
                        ref_pref_mean=ref_pref_mean_g,
                    )
                loss = loss + float(dit_loss_weight) * ref_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if ema is not None:
                ema.update(net)
        sched.step()

        cur_raw = evaluate()
        sc_raw = score_fn(cur_raw)
        if sc_raw > best_sc:
            best_sc = sc_raw
            best_st = cur_raw
            best_src = f"raw@{ep + 1}"
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        cur_disp = cur_raw
        if ema is not None and (ep + 1 >= max(4, epochs // 5) or ep + 1 == epochs):
            bak = ema.apply_to(net)
            cur_ema = evaluate()
            sc_ema = score_fn(cur_ema)
            if sc_ema > best_sc:
                best_sc = sc_ema
                best_st = cur_ema
                best_src = f"ema@{ep + 1}"
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if sc_ema >= sc_raw:
                cur_disp = cur_ema
            ema.restore(net, bak)

        if (ep + 1) % 8 == 0 or ep + 1 == epochs or ep == 0:
            ref_s = (
                f" | REF_TYPO r2={cur_disp['refiner_typo_r2']:+.4f} ALL r2={cur_disp['refiner_all_r2']:+.4f}"
                if refiner is not None
                else ""
            )
            print(
                f"  [DIRECT-SEQ] ep {ep + 1:2d}/{epochs} | ALL cos={cur_disp['all_cos']:.4f} r2={cur_disp['all_r2']:+.4f} | "
                f"TYPO cos={cur_disp['typo_cos']:.4f} r2={cur_disp['typo_r2']:+.4f} | "
                f"L0_TYPO r2={cur_disp['dit_typo_r2']:+.4f}{ref_s} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    if best_state is not None:
        net.load_state_dict(best_state)
    print(f"[DIRECT-SEQ BEST] ({best_src}) {best_st}", flush=True)
    return net, best_st


@torch.no_grad()
def compute_refined_direct_bases(net, seqs, bases, ridge, seq_input="base_plus_emb", emb_dim=2048, batch_size=32, device="cuda"):
    """Run fitted `direct_net` in eval mode to obtain refined standardized `yn_final` per sequence."""
    net.eval()
    d_out = ridge["mean_out"].shape[0]
    use_emb = seq_input == "base_plus_emb" and emb_dim > 0
    d_seq_in = (d_out + emb_dim) if use_emb else d_out
    emb_m_in = ridge["mean_in"][-emb_dim:].float() if use_emb else None
    emb_s_in = ridge["std_in"][-emb_dim:].float() if use_emb else None

    out = [None] * len(seqs)
    for i in range(0, len(seqs), batch_size):
        idxs = list(range(i, min(len(seqs), i + batch_size)))
        B = len(idxs)
        Lm = max(seqs[k]["y_direct"].shape[0] for k in idxs)
        Base = torch.zeros(B, Lm, d_out, dtype=torch.bfloat16)
        Sin = torch.zeros(B, Lm, d_seq_in, dtype=torch.bfloat16) if use_emb else None
        vm = torch.zeros(B, Lm, dtype=torch.bool)
        sp = torch.zeros(B, Lm, dtype=torch.long)
        sl = torch.zeros(B, Lm, dtype=torch.long)
        for bi, k in enumerate(idxs):
            L = seqs[k]["y_direct"].shape[0]
            Base[bi, :L] = bases[k]
            if use_emb:
                emb_n = ((seqs[k]["x"][:, -emb_dim:].float() - emb_m_in) / emb_s_in).to(torch.bfloat16)
                Sin[bi, :L, :d_out] = bases[k]
                Sin[bi, :L, d_out:] = emb_n
            vm[bi, :L] = True
            sp[bi, :L] = seqs[k]["split_pos"].long()
            sl[bi, :L] = seqs[k]["split_len"].long()
        use_amp_ref = str(device).startswith("cuda") and torch.cuda.is_available()
        s_in = (Sin if use_emb else Base).to(device)
        vm_g, sp_g, sl_g = vm.to(device), sp.to(device), sl.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp_ref):
            delta = net(s_in if use_amp_ref else s_in.float(), valid_mask=vm_g, split_pos=sp_g, split_len=sl_g)
        yn_fin = (Base.to(device).float() + delta.float()).to(torch.bfloat16).cpu()
        for bi, k in enumerate(idxs):
            L = seqs[k]["y_direct"].shape[0]
            out[k] = yn_fin[bi, :L].contiguous()
    return out


def build_cap_contexts(
    seqs, base_list, refined_list, ridge, cap_input="refined", cap_xn_slice=None, cap_xn_slices=None, emb_dim=2048
):
    """Assemble per-sequence `ctx` tensors matching `projector._build_cap_context` exactly."""
    m_in = ridge["mean_in"].float()
    s_in = ridge["std_in"].float()
    ctxs = []
    for s, b, r in zip(seqs, base_list, refined_list):
        if cap_input == "base":
            ctxs.append(b)
        elif cap_input == "refined":
            ctxs.append(r)
        elif cap_input == "refined_plus_emb":
            emb_n = ((s["x"][:, -emb_dim:].float() - m_in[-emb_dim:]) / s_in[-emb_dim:]).to(torch.bfloat16)
            ctxs.append(torch.cat([r, emb_n], dim=-1).contiguous())
        elif cap_input in ("refined_plus_xn_slice", "xn_slice"):
            if cap_xn_slices:
                parts = [
                    ((s["x"][:, int(s0):int(s1)].float() - m_in[int(s0):int(s1)]) / s_in[int(s0):int(s1)]).to(torch.bfloat16)
                    for s0, s1 in cap_xn_slices
                ]
                x_sl = torch.cat(parts, dim=-1)
            else:
                s0, s1 = int(cap_xn_slice[0]), int(cap_xn_slice[1])
                x_sl = ((s["x"][:, s0:s1].float() - m_in[s0:s1]) / s_in[s0:s1]).to(torch.bfloat16)
            ctxs.append(x_sl.contiguous() if cap_input == "xn_slice" else torch.cat([r, x_sl], dim=-1).contiguous())
        elif cap_input == "refined_plus_xn":
            xn = ((s["x"].float() - m_in) / s_in).to(torch.bfloat16)
            ctxs.append(torch.cat([r, xn], dim=-1).contiguous())
        else:
            raise ValueError(f"Unsupported cap_input: {cap_input!r}")
    return ctxs


def centered_cap_dit_loss(pred, target, cap_dit, cap_dit_mean):
    """Centered J-Space loss inside Ming's `cap_embedder` (FP32, strips constant query slot bias)."""
    B, Q, D = pred.shape
    ep = cap_dit(pred.float().reshape(-1, D)).view(B, Q, -1)
    with torch.no_grad():
        et = cap_dit(target.float().reshape(-1, D)).view(B, Q, -1)
        et_c = et - cap_dit_mean
        rms = et_c.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
    ep_c = ep - cap_dit_mean
    l_h = F.smooth_l1_loss(ep_c / rms, et_c / rms, beta=1.0)
    l_c = (1.0 - F.cosine_similarity(ep_c.reshape(-1, ep_c.shape[-1]), et_c.reshape(-1, et_c.shape[-1]), dim=-1)).mean()
    l_r = ((ep_c - et_c).norm(dim=-1) / et_c.norm(dim=-1).clamp(min=1e-6)).mean()
    return l_h + 1.0 * l_c + 0.35 * l_r


def train_cap_resampler(
    tr_seqs,
    te_seqs,
    tr_ctx,
    te_ctx,
    prefix_out,
    cap_mode="direct",
    d_model=1024,
    n_layers=4,
    n_heads=0,
    dropout=0.15,
    weight_decay=0.04,
    cross_rope=False,
    qk_norm=True,
    norm_type="rms",
    layerscale_init=0.1,
    per_slot_std=True,
    ema_decay=0.995,
    epochs=50,
    batch_size=16,
    lr=4e-4,
    cap_dit=None,
    refiner=None,
    dit_loss_mode="full_refiner",
    dit_loss_weight=0.5,
    direct_cross_weight=0.25,
    device="cuda",
):
    """Train 256-query QueryResampler for Ming's `cap_feats` (direct) or `pre_conn` (hybrid)."""
    if n_heads <= 0:
        n_heads = max(1, int(d_model) // 64)
    tgt_key = "cap_feats" if cap_mode == "direct" else "pre_conn"
    y_tr = torch.stack([s[tgt_key].float() for s in tr_seqs], 0)
    y_te = torch.stack([s[tgt_key].float() for s in te_seqs], 0).to(device)
    n_q, d_cap = y_tr.shape[1], y_tr.shape[2]
    d_ctx = tr_ctx[0].shape[-1]

    cap_mean = y_tr.mean(dim=0, keepdim=True).to(device)  # [1, 256, d_cap] FP32
    y_centered = y_tr - y_tr.mean(dim=0, keepdim=True)
    if per_slot_std:
        cap_std = y_centered.std(dim=0).clamp(min=1e-4).to(device)  # [256, d_cap] FP32
    else:
        cap_std = y_centered.std(dim=(0, 1)).clamp(min=1e-4).to(device)  # [d_cap] FP32

    use_cap_dit = (cap_mode == "direct") and (cap_dit is not None) and (float(dit_loss_weight) > 0.0)
    use_refiner = (
        (cap_mode == "direct")
        and (dit_loss_mode == "full_refiner")
        and (refiner is not None)
        and (float(dit_loss_weight) > 0.0)
    )
    pref_g = prefix_out.float().to(device)

    cap_dit_mean = None
    if cap_mode == "direct" and cap_dit is not None:
        with torch.no_grad():
            acc = None
            for i in range(0, y_tr.shape[0], 16):
                eb = cap_dit(y_tr[i : i + 16].to(device).reshape(-1, d_cap))
                eb = eb.view(-1, n_q, eb.shape[-1])
                acc = eb.sum(0, keepdim=True) if acc is None else (acc + eb.sum(0, keepdim=True))
            cap_dit_mean = acc / float(y_tr.shape[0])

    ref_cap_mean = None
    if cap_mode == "direct" and refiner is not None:
        with torch.no_grad():
            acc = None
            sample_n = min(len(tr_seqs), 256)
            step = max(1, len(tr_seqs) // sample_n)
            idxs_m = list(range(0, len(tr_seqs), step))[:sample_n]
            for i in range(0, len(idxs_m), 16):
                sub = idxs_m[i : i + 16]
                B_s = len(sub)
                Lm = max(tr_seqs[k]["y_direct"].shape[0] for k in sub)
                D_dir = tr_seqs[sub[0]]["y_direct"].shape[1]
                dir_b = torch.zeros(B_s, Lm, D_dir, dtype=torch.float32, device=device)
                vm_b = torch.zeros(B_s, Lm, dtype=torch.bool, device=device)
                for bi, k in enumerate(sub):
                    L = tr_seqs[k]["y_direct"].shape[0]
                    dir_b[bi, :L] = tr_seqs[k]["y_direct"].float().to(device)
                    vm_b[bi, :L] = True
                pref_b = pref_g.unsqueeze(0).expand(B_s, -1, -1)
                full_vm = torch.cat(
                    [torch.ones((B_s, n_q + pref_g.shape[0]), dtype=torch.bool, device=device), vm_b], dim=1
                )
                cap_b = y_tr[sub].to(device)
                rf = refiner.forward_joint(cap_b, torch.cat([pref_b, dir_b], dim=1), valid_mask=full_vm)[:, :n_q]
                acc = rf.sum(0, keepdim=True) if acc is None else (acc + rf.sum(0, keepdim=True))
            ref_cap_mean = acc / float(len(idxs_m))

    net = seq_connector.QueryResampler(
        d_ctx=d_ctx,
        d_out=d_cap,
        n_queries=n_q,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        ffn_mult=2,
        dropout=dropout,
        cross_rope=cross_rope,
        use_ctx_pos=(not cross_rope),
        qk_norm=qk_norm,
        norm_type=norm_type,
        layerscale_init=layerscale_init,
    ).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    print(
        f"[CAP-RESAMP] Params={n_params/1e6:.1f}M (d_ctx={d_ctx} -> d={d_model} x {n_layers}L h={n_heads} -> {d_cap}) | "
        f"cross_rope={cross_rope} qk_norm={qk_norm} norm={norm_type} ls={layerscale_init} per_slot_std={per_slot_std} | "
        f"refiner_loss={use_refiner}",
        flush=True,
    )

    ema = _ModelEMA(net, decay=ema_decay) if float(ema_decay) > 0.0 else None
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    warmup = min(4, max(1, epochs // 10))

    def lr_lambda(ep):
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / max(1.0, float(epochs - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    def make_batch(seqs, ctxs, idxs, need_dir=False):
        B = len(idxs)
        Lm = max(ctxs[k].shape[0] for k in idxs)
        C = torch.zeros(B, Lm, d_ctx, dtype=torch.bfloat16)
        vm = torch.zeros(B, Lm, dtype=torch.bool)
        for i, k in enumerate(idxs):
            L = ctxs[k].shape[0]
            C[i, :L] = ctxs[k]
            vm[i, :L] = True
        dir_b = None
        if need_dir:
            D_dir = seqs[idxs[0]]["y_direct"].shape[1]
            dir_b = torch.zeros(B, Lm, D_dir, dtype=torch.float32)
            for i, k in enumerate(idxs):
                L = seqs[k]["y_direct"].shape[0]
                dir_b[i, :L] = seqs[k]["y_direct"].float()
            dir_b = dir_b.to(device, non_blocking=True)
        return C.to(device, non_blocking=True), vm.to(device, non_blocking=True), dir_b

    use_amp = str(device).startswith("cuda") and torch.cuda.is_available()

    def evaluate():
        net.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(te_seqs), batch_size):
                C, vm, _ = make_batch(te_seqs, te_ctx, list(range(i, min(len(te_seqs), i + batch_size))))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    d = net(C if use_amp else C.float(), valid_mask=vm)
                preds.append(d.float() * cap_std + cap_mean)
        P = torch.cat(preds, 0)
        dp, dt = P - cap_mean, y_te - cap_mean
        q_r2 = 1.0 - float(((dp - dt).pow(2).sum() / dt.pow(2).sum().clamp(min=1e-6)).item())
        q_cos = F.cosine_similarity(dp.reshape(-1, d_cap), dt.reshape(-1, d_cap), dim=-1).mean().item()
        dit_qr2, dit_qcos = 0.0, 0.0
        if cap_dit_mean is not None:
            with torch.no_grad():
                ep = cap_dit(P.reshape(-1, d_cap)).view(P.shape[0], n_q, -1) - cap_dit_mean
                et = cap_dit(y_te.reshape(-1, d_cap)).view(y_te.shape[0], n_q, -1) - cap_dit_mean
                dit_qr2 = 1.0 - float(((ep - et).pow(2).sum() / et.pow(2).sum().clamp(min=1e-6)).item())
                dit_qcos = F.cosine_similarity(ep.reshape(-1, ep.shape[-1]), et.reshape(-1, et.shape[-1]), dim=-1).mean().item()
        ref_qr2, ref_qcos = 0.0, 0.0
        if refiner is not None and cap_mode == "direct":
            gt_dir_list = [s["y_direct"] for s in te_seqs]
            rj = eval_joint_ming_refiner(
                refiner, te_seqs, gt_dir_list, P.cpu(), pref_g, ref_cap_mean=ref_cap_mean, batch_size=batch_size, device=device
            )
            ref_qr2 = rj["refiner_cap_q_r2"]
            ref_qcos = rj["refiner_cap_q_cos"]
        return {
            "q_r2": q_r2,
            "q_cos": q_cos,
            "dit_q_r2": dit_qr2,
            "dit_q_cos": dit_qcos,
            "refiner_cap_q_r2": ref_qr2,
            "refiner_cap_q_cos": ref_qcos,
        }

    def score_fn(st):
        if use_refiner:
            return 0.65 * st["refiner_cap_q_r2"] + 0.35 * st["dit_q_r2"]
        if use_cap_dit:
            return st["dit_q_r2"]
        return st["q_r2"]

    best_st = evaluate()
    best_sc = score_fn(best_st)
    best_state = None
    best_src = "init"
    rng = random.Random(42)
    tr_lens = [c.shape[0] for c in tr_ctx]
    t0 = time.perf_counter()

    for ep in range(epochs):
        net.train()
        batches = _length_bucketed_batches(tr_lens, batch_size, rng)
        for idxs in batches:
            C, vm, dir_b = make_batch(tr_seqs, tr_ctx, idxs, need_dir=use_refiner)
            yt = y_tr[idxs].to(device)
            yn_t = (yt - cap_mean) / cap_std
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                delta = net(C if use_amp else C.float(), valid_mask=vm)
            # Strictly FP32 outside autocast so high-range cap_mean (~996) suffers zero BF16 rounding!
            delta_f = delta.float()
            pred = delta_f * cap_std + cap_mean
            loss = F.smooth_l1_loss(delta_f, yn_t, beta=1.0)
            loss = loss + 0.5 * (
                1.0 - F.cosine_similarity((pred - cap_mean).reshape(-1, d_cap), (yt - cap_mean).reshape(-1, d_cap), dim=-1)
            ).mean()
            if use_cap_dit:
                loss = loss + float(dit_loss_weight) * centered_cap_dit_loss(pred, yt, cap_dit, cap_dit_mean)
            if use_refiner:
                B_cur = pred.shape[0]
                pref_b = pref_g.unsqueeze(0).expand(B_cur, -1, -1)
                dir_full = torch.cat([pref_b, dir_b], dim=1)
                dir_vm = torch.cat(
                    [torch.ones((B_cur, pref_g.shape[0]), dtype=torch.bool, device=device), vm], dim=1
                )
                loss = loss + float(dit_loss_weight) * ming_refiner_cap_loss(
                    refiner,
                    pred,
                    yt,
                    dir_full,
                    valid_mask=dir_vm,
                    ref_cap_mean=ref_cap_mean,
                    direct_cross_weight=direct_cross_weight,
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if ema is not None:
                ema.update(net)
        sched.step()

        cur_raw = evaluate()
        sc_raw = score_fn(cur_raw)
        if sc_raw > best_sc:
            best_sc = sc_raw
            best_st = cur_raw
            best_src = f"raw@{ep + 1}"
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        cur_disp = cur_raw
        if ema is not None and (ep + 1 >= max(4, epochs // 5) or ep + 1 == epochs):
            bak = ema.apply_to(net)
            cur_ema = evaluate()
            sc_ema = score_fn(cur_ema)
            if sc_ema > best_sc:
                best_sc = sc_ema
                best_st = cur_ema
                best_src = f"ema@{ep + 1}"
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if sc_ema >= sc_raw:
                cur_disp = cur_ema
            ema.restore(net, bak)

        if (ep + 1) % 10 == 0 or ep + 1 == epochs or ep == 0:
            ref_s = f" | REF q_R2={cur_disp['refiner_cap_q_r2']:+.4f}" if refiner is not None else ""
            print(
                f"  [CAP-RESAMP] ep {ep + 1:2d}/{epochs} | q_R2={cur_disp['q_r2']:+.4f} q_cos={cur_disp['q_cos']:.4f} | "
                f"DiT q_R2={cur_disp['dit_q_r2']:+.4f} q_cos={cur_disp['dit_q_cos']:.4f}{ref_s} "
                f"({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    if best_state is not None:
        net.load_state_dict(best_state)
    print(f"[CAP-RESAMP BEST] ({best_src}) {best_st}", flush=True)
    return net, cap_mean.squeeze(0).cpu(), cap_std.cpu(), ref_cap_mean.cpu() if ref_cap_mean is not None else None, best_st


def save_ming_adapter(
    path,
    ridge,
    prefix_out,
    suffix_ids,
    clamp_lo,
    clamp_hi,
    layers,
    te_name,
    source_model,
    meta_extra,
    direct_net=None,
    seq_input="base_plus_emb",
    cap_net=None,
    cap_mean=None,
    cap_std=None,
    cap_mode="direct",
    cap_input="refined",
    cap_xn_slice=None,
    cap_xn_slices=None,
    cap_residual_scale=1.0,
    empty_cap_out=None,
    empty_direct_out=None,
    emb_dim=2048,
    source_file="",
    source_sha256="",
):
    # Save 1D stats, exact prefix_out, cap_mean, cap_std, and empty uncond in FP32 (zero BF16/FP16 drift!)
    tensors = {
        "mean_in": ridge["mean_in"].float().contiguous(),
        "std_in": ridge["std_in"].float().contiguous(),
        "mean_out": ridge["mean_out"].float().contiguous(),
        "std_out": ridge["std_out"].float().contiguous(),
        "prefix_out": prefix_out.float().contiguous(),
        "clamp_lo": clamp_lo.float().contiguous(),
        "clamp_hi": clamp_hi.float().contiguous(),
    }
    if "W_u" in ridge and "W_v" in ridge:
        tensors["W_u"] = ridge["W_u"].half().contiguous()
        tensors["W_v"] = ridge["W_v"].half().contiguous()
        d_in, d_out = int(ridge["W_u"].shape[0]), int(ridge["W_v"].shape[1])
    else:
        tensors["W"] = ridge["W"].half().contiguous()
        d_in, d_out = int(ridge["W"].shape[0]), int(ridge["W"].shape[1])

    te_base = os.path.basename(te_name) if te_name else ""
    meta = {
        "target_profile": "ming_image",
        "unpack_target_vocab": "ming_image",
        "unpack_n_to_1": "last",
        "target_embed_model": te_base,
        "target_embed_dim": str(int(emb_dim)),
        "suffix_ids": json.dumps([int(x) for x in suffix_ids]),
        "tap": str(int(layers[-1])),
        "layers": json.dumps([int(x) for x in layers]),
        "d_in": str(d_in),
        "d_out": str(d_out),
        "lambda": str(ridge["lam_main"]),
        "lambda_emb": str(ridge["lam_emb"]),
        "block_lambdas": json.dumps([round(float(x), 3) for x in ridge.get("block_lambdas", [])]),
        "source_model": source_model,
        "source_file": source_file,
        "source_sha256": source_sha256,
        "target_model": te_base or "ming_image_0.2_ling_mini_2.0",
        "cap_mode": cap_mode,
        "cap_input": cap_input,
    }
    if "W_u" in ridge and "W_v" in ridge:
        meta["rank"] = str(int(ridge["W_u"].shape[1]))
    if cap_xn_slices is not None:
        meta["cap_xn_slices"] = json.dumps([[int(s0), int(s1)] for s0, s1 in cap_xn_slices])
    elif cap_xn_slice is not None:
        meta["cap_xn_slice"] = json.dumps([int(cap_xn_slice[0]), int(cap_xn_slice[1])])
    if direct_net is not None:
        tensors.update(seq_connector.state_dict_prefixed(direct_net, prefix="seq.", dtype=torch.bfloat16))
        meta["connector_type"] = "seq_base_refine_v2"
        meta["seq_input"] = str(seq_input)
        meta["seq_config"] = json.dumps(direct_net.config)
    if cap_mean is not None:
        tensors["cap_mean"] = cap_mean.float().contiguous()
    if cap_std is not None and cap_net is not None:
        tensors["cap_std"] = (cap_std.float() * float(cap_residual_scale)).contiguous()
        meta["cap_residual_scale"] = str(float(cap_residual_scale))
    if cap_net is not None:
        tensors.update(seq_connector.state_dict_prefixed(cap_net, prefix="cap.", dtype=torch.bfloat16))
        meta["cap_config"] = json.dumps(cap_net.config)
    if empty_cap_out is not None and empty_direct_out is not None:
        tensors["empty_cap_out"] = empty_cap_out.float().contiguous()
        tensors["empty_direct_out"] = empty_direct_out.float().contiguous()
    meta.update({k: str(v) for k, v in meta_extra.items()})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    save_file(tensors, path, metadata=meta)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"[SAVE] {path} ({size_mb:.1f} MB)", flush=True)
    return size_mb


def main():
    parser = argparse.ArgumentParser(description="Calibrate a Universal Conditioner adapter for Ming Image 0.2 Design.")
    parser.add_argument("--server-url", default=encoder.DEFAULT_URL)
    parser.add_argument("--source-model", default="igorls/Qwen3.8-27B-Uncensored-NVFP4-NInfer")
    parser.add_argument("--source-file", default="")
    parser.add_argument("--source-sha256", default="")
    parser.add_argument("--ming-te", default="ming_image_0.2_ling_mini_2.0_w4a8.safetensors")
    parser.add_argument("--dit-model", default="ming_image_0.2_design_bf16.safetensors")
    parser.add_argument("--dit-loss-mode", default="full_refiner", choices=("none", "layer0_qkv", "full_refiner"))
    parser.add_argument("--dit-loss-weight", type=float, default=0.08)
    parser.add_argument("--refiner-pred-cap", default="mean", choices=("gt", "mean"))
    parser.add_argument("--refiner-cap-cross-weight", type=float, default=0.12)
    parser.add_argument("--refiner-center-direct", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prompts-json", default="")
    parser.add_argument("--n-prompts", type=int, default=4500)
    parser.add_argument("--layers", default="3,7,15,23,35,51,55,63")
    parser.add_argument("--select-layers", default="", help="Optional comma-separated subset of cached layers")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ridge-mode", default="multi_block", choices=("two_block", "multi_block"))
    parser.add_argument("--rank", type=int, default=0, help="Balanced DiT-weighted low-rank SVD (0 = dense)")
    parser.add_argument("--svd-gram", default="full", choices=("l0_qkv", "full"), help="Sensitivity Gram for low-rank SVD")
    parser.add_argument("--seq-input", default="base_plus_emb", choices=("base", "base_plus_emb"))
    parser.add_argument("--direct-d-model", type=int, default=1280)
    parser.add_argument("--direct-layers", type=int, default=4)
    parser.add_argument("--direct-heads", type=int, default=0, help="0 = auto (d_model // 64)")
    parser.add_argument("--direct-ffn-mult", type=int, default=2)
    parser.add_argument("--direct-dropout", type=float, default=0.12)
    parser.add_argument("--direct-wd", type=float, default=0.03)
    parser.add_argument("--direct-lr", type=float, default=2.5e-4)
    parser.add_argument("--direct-batch-size", type=int, default=24)
    parser.add_argument("--direct-epochs", type=int, default=56)
    parser.add_argument("--typo-weight", type=float, default=3.0)
    parser.add_argument("--split-typo-weight", type=float, default=3.5, help="Extra weight on non-1:1 split typography tokens")
    parser.add_argument("--suffix-weight", type=float, default=2.5, help="Weight on causal prompt-summary suffix tokens")
    parser.add_argument("--qk-norm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--norm-type", default="rms", choices=("layer", "rms"))
    parser.add_argument("--layerscale-init", type=float, default=0.1)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--length-bucket", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cap-skip", action=argparse.BooleanOptionalAction, default=True, help="Ship FP32 cap_mean only (default True; pass --no-cap-skip to train QueryResampler)")
    parser.add_argument("--cap-mode", default="direct", choices=("direct", "pre_conn"))
    parser.add_argument(
        "--cap-input",
        default="refined_plus_xn_slice",
        choices=("base", "refined", "refined_plus_emb", "refined_plus_xn_slice", "xn_slice"),
    )
    parser.add_argument("--cap-xn-layers", type=int, default=2, help="Fallback: deepest K layers when --cap-xn-select is empty")
    parser.add_argument("--cap-xn-select", default="7,23,63", help="Comma-separated source layer indices for *_xn_slice (e.g. '7,23,63' or '7,63')")
    parser.add_argument("--cap-cross-rope", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cap-per-slot-std", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cap-residual-scale", type=float, default=1.0)
    parser.add_argument("--cap-d-model", type=int, default=1024)
    parser.add_argument("--cap-layers", type=int, default=4)
    parser.add_argument("--cap-heads", type=int, default=0, help="0 = auto (cap_d_model // 64)")
    parser.add_argument("--cap-dropout", type=float, default=0.15)
    parser.add_argument("--cap-wd", type=float, default=0.04)
    parser.add_argument("--cap-lr", type=float, default=4e-4)
    parser.add_argument("--cap-batch-size", type=int, default=16)
    parser.add_argument("--cap-epochs", type=int, default=50)
    parser.add_argument("--cache-path", default="")
    parser.add_argument("--oof-cache", default="", help="Optional path to cache/reuse Ridge + 5-fold OOF bases across ablations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--out-dir", default="./adapters/ming-image-0.2")
    parser.add_argument("--out-prefix", default="unicond-ming02-v1")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    empty_cap_out = None
    empty_direct_out = None

    if args.cache_path and os.path.isfile(args.cache_path):
        try:
            blob = torch.load(args.cache_path, map_location="cpu", weights_only=True)
        except Exception:
            blob = torch.load(args.cache_path, map_location="cpu", weights_only=False)
        layers = [int(x) for x in blob["layers"]]
        prefix_out = blob["prefix_out"].float()
        suffix_ids = [int(x) for x in blob["suffix_ids"]]
        empty_cap_out = blob.get("empty_cap_out")
        empty_direct_out = blob.get("empty_direct_out")
        seqs = blob["seqs"]
        n_bf_suf = _backfill_is_suffix(seqs, suffix_ids)
        bf_msg = f", backfilled_is_suffix={n_bf_suf}" if n_bf_suf else ""
        print(
            f"[CACHE] Loaded {len(seqs)} Ming sequences from {args.cache_path} "
            f"(layers={layers}, empty_cached={empty_cap_out is not None}{bf_msg})",
            flush=True,
        )
    else:
        if not args.prompts_json:
            raise ValueError("--prompts-json is required when --cache-path does not exist")
        with open(args.prompts_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
        prompts = [x["prompt"] if isinstance(x, dict) else str(x) for x in raw]
        random.Random(42).shuffle(prompts)
        prompts = prompts[: args.n_prompts]
        targets, info = extract_ming_targets(args.ming_te, prompts)
        seqs = collect_ming_multilayer(args.server_url, layers, targets, args.ming_te, workers=args.workers)
        prefix_out = info["prefix_out"]
        suffix_ids = info["suffix_ids"]
        empty_cap_out = info["empty_cap_out"]
        empty_direct_out = info["empty_direct_out"]
        if args.cache_path:
            os.makedirs(os.path.dirname(os.path.abspath(args.cache_path)), exist_ok=True)
            torch.save({"layers": layers, **info, "seqs": seqs}, args.cache_path)
            print(f"[CACHE] Saved {args.cache_path}", flush=True)
        if args.extract_only:
            return

    emb_dim = 2048
    if args.select_layers:
        sel_l = [int(x.strip()) for x in args.select_layers.split(",") if x.strip()]
        seqs, layers = _subset_cached_layers(seqs, layers, sel_l, emb_dim=emb_dim)

    n_tr = int(len(seqs) * 0.9)
    tr_seqs, te_seqs = seqs[:n_tr], seqs[n_tr:]
    d_in_total = int(tr_seqs[0]["x"].shape[-1])
    d_main = d_in_total - emb_dim
    layer_dim = d_main // len(layers)
    if layer_dim * len(layers) + emb_dim != d_in_total:
        raise ValueError(f"Unexpected feature width d_in={d_in_total} for {len(layers)} layers + emb_dim={emb_dim}")
    block_sizes = [layer_dim] * len(layers) + [emb_dim]

    refiner = None
    direct_dit = None
    cap_dit = None
    if args.dit_model:
        refiner = load_dit_reader(args.dit_model, "ming_refiner")
        direct_dit = refiner.direct_layer0_reader()
        cap_dit = refiner.cap_reader()
        print(
            f"[DIT] Loaded MingContextRefinerReader ({len(refiner.blocks)}L, {os.path.basename(args.dit_model)})",
            flush=True,
        )

    ridge_lr_stats = None
    oof_loaded = False
    svd_gram_key = args.svd_gram if (args.rank > 0 and refiner is not None) else "none"
    if args.oof_cache and os.path.isfile(args.oof_cache):
        try:
            ob = torch.load(args.oof_cache, map_location="cpu", weights_only=True)
        except Exception:
            ob = torch.load(args.oof_cache, map_location="cpu", weights_only=False)
        if _oof_cache_matches(ob, layers, args.ridge_mode, args.rank, len(tr_seqs), svd_gram_key):
            ridge = ob["ridge"]
            clamp_lo = ob["clamp_lo"]
            clamp_hi = ob["clamp_hi"]
            oof_bases = ob["oof_bases"]
            te_bases = ob["te_bases"]
            ridge_lr_stats = ob.get("ridge_lr_stats")
            oof_loaded = True
            print(
                f"[OOF-CACHE] Loaded Ridge + 5-fold OOF bases from {args.oof_cache} (svd_gram={svd_gram_key})",
                flush=True,
            )
        else:
            ob_svd_gram = ob.get("svd_gram") or ("none" if int(ob.get("rank", 0)) == 0 else "l0_qkv")
            print(
                f"[OOF-CACHE] Miss for {args.oof_cache}: cached=(layers={ob.get('layers')}, mode={ob.get('ridge_mode')}, "
                f"rank={ob.get('rank')}, n_tr={ob.get('n_tr')}, svd_gram={ob_svd_gram}) vs "
                f"req=(layers={layers}, mode={args.ridge_mode}, rank={args.rank}, n_tr={len(tr_seqs)}, svd_gram={svd_gram_key})",
                flush=True,
            )

    if not oof_loaded:
        Ytr_all = torch.cat([s["y_direct"] for s in tr_seqs], 0)
        direct_gram = None
        if refiner is not None and args.svd_gram == "full":
            idx_j = torch.linspace(0, Ytr_all.shape[0] - 1, min(256, Ytr_all.shape[0])).long()
            direct_gram = refiner.direct_full_sensitivity_gram(Ytr_all[idx_j])
        elif direct_dit is not None:
            idx_j = torch.linspace(0, Ytr_all.shape[0] - 1, min(256, Ytr_all.shape[0])).long()
            direct_gram = direct_dit.sensitivity_gram(Ytr_all[idx_j])

        ridge = fit_ming_ridge(
            tr_seqs,
            te_seqs,
            block_sizes=block_sizes,
            ridge_mode=args.ridge_mode,
            dit_reader=direct_dit,
        )
        if args.rank > 0:
            wu, wv, en = factorize_low_rank_w(ridge["W"], args.rank, std_out=ridge["std_out"], dit_gram=direct_gram)
            ridge["W_u"], ridge["W_v"] = wu, wv
            # Evaluate actual low-rank W_u @ W_v on held-out test set
            Xte = torch.cat([s["x"] for s in te_seqs], 0)
            Yte = torch.cat([s["y_direct"] for s in te_seqs], 0).float().cuda()
            Tte = torch.cat([s["typo"] for s in te_seqs], 0).cuda()
            Xte_n = (Xte.float().cuda() - ridge["mean_in"].cuda()) / ridge["std_in"].cuda()
            pred_lr = ((Xte_n @ wu.cuda()) @ wv.cuda()) * ridge["std_out"].cuda() + ridge["mean_out"].cuda()
            lrc, lrr2, _, _ = eval_masked(pred_lr, Yte)
            lrtc, lrtr2, _, _ = eval_masked(pred_lr, Yte, Tte)
            dt_r2 = 0.0
            dit_s = ""
            if direct_dit is not None:
                _, dt_r2 = eval_dit_reader(pred_lr, Yte, direct_dit, mask=Tte)[:2]
                dit_s = f" | L0_TYPO r2={dt_r2:+.4f}"
            ridge_lr_stats = {"energy": en, "all_cos": lrc, "all_r2": lrr2, "typo_cos": lrtc, "typo_r2": lrtr2, "dit_typo_r2": dt_r2}
            print(
                f"[LOW-RANK W] rank={args.rank} energy={en * 100:.2f}% | W_u={tuple(wu.shape)} W_v={tuple(wv.shape)} | "
                f"ALL cos={lrc:.4f} r2={lrr2:+.4f} | TYPO cos={lrtc:.4f} r2={lrtr2:+.4f}{dit_s}",
                flush=True,
            )
            del Xte, Yte, Tte, Xte_n, pred_lr

        Ytr_f = Ytr_all.float()
        clamp_lo = Ytr_f.min(dim=0).values - 2.0 * ridge["std_out"]
        clamp_hi = Ytr_f.max(dim=0).values + 2.0 * ridge["std_out"]
        del Ytr_all, Ytr_f
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        oof_bases, te_bases = compute_oof_direct_bases(
            tr_seqs, te_seqs, ridge, n_folds=5, rank=args.rank, dit_gram=direct_gram
        )
        if args.oof_cache:
            os.makedirs(os.path.dirname(os.path.abspath(args.oof_cache)), exist_ok=True)
            ridge_save = {k: v for k, v in ridge.items() if k != "W" or args.rank == 0}
            torch.save(
                {
                    "layers": layers,
                    "ridge_mode": args.ridge_mode,
                    "rank": int(args.rank),
                    "svd_gram": svd_gram_key,
                    "n_tr": len(tr_seqs),
                    "ridge": ridge_save,
                    "clamp_lo": clamp_lo,
                    "clamp_hi": clamp_hi,
                    "oof_bases": oof_bases,
                    "te_bases": te_bases,
                    "ridge_lr_stats": ridge_lr_stats,
                },
                args.oof_cache,
            )
            print(f"[OOF-CACHE] Saved {args.oof_cache}", flush=True)

    # Precompute FP32 cap_mean from training split (99.989% energy anchor)
    cap_mean_tr = torch.stack([s["cap_feats"].float() for s in tr_seqs], 0).mean(dim=0).contiguous()
    dit_lw = args.dit_loss_weight if (args.dit_loss_mode != "none" and refiner is not None) else 0.0
    direct_net, d_st = train_direct_seq_connector(
        tr_seqs,
        te_seqs,
        oof_bases,
        te_bases,
        ridge,
        prefix_out=prefix_out,
        cap_mean=cap_mean_tr,
        seq_input=args.seq_input,
        emb_dim=emb_dim,
        d_model=args.direct_d_model,
        n_layers=args.direct_layers,
        n_heads=args.direct_heads,
        ffn_mult=args.direct_ffn_mult,
        dropout=args.direct_dropout,
        weight_decay=args.direct_wd,
        qk_norm=args.qk_norm,
        norm_type=args.norm_type,
        layerscale_init=args.layerscale_init,
        epochs=args.direct_epochs,
        batch_size=args.direct_batch_size,
        lr=args.direct_lr,
        ema_decay=args.ema_decay,
        length_bucket=args.length_bucket,
        typo_weight=args.typo_weight,
        split_typo_weight=args.split_typo_weight,
        suffix_weight=args.suffix_weight,
        dit_loss_mode=args.dit_loss_mode,
        dit_reader=direct_dit,
        refiner=refiner,
        dit_loss_weight=dit_lw,
        refiner_pred_cap=args.refiner_pred_cap,
        refiner_cap_cross_weight=args.refiner_cap_cross_weight,
        refiner_center_direct=args.refiner_center_direct,
    )

    cap_net = None
    cap_mean = cap_mean_tr
    cap_std = None
    cap_xn_slice = None
    cap_xn_slices = None
    c_st = {"q_r2": 0.0, "q_cos": 0.0, "dit_q_r2": 0.0, "dit_q_cos": 0.0, "refiner_cap_q_r2": 0.0, "refiner_cap_q_cos": 0.0}
    ref_cap_mean = None

    tr_refined = compute_refined_direct_bases(direct_net, tr_seqs, oof_bases, ridge, seq_input=args.seq_input, emb_dim=emb_dim)
    te_refined = compute_refined_direct_bases(direct_net, te_seqs, te_bases, ridge, seq_input=args.seq_input, emb_dim=emb_dim)

    if not args.cap_skip:
        if args.cap_input in ("refined_plus_xn_slice", "xn_slice"):
            idx_map = {int(l): i for i, l in enumerate(layers)}
            sel_cap_layers = [int(x.strip()) for x in args.cap_xn_select.split(",") if x.strip()] if args.cap_xn_select else []
            sel_cap_layers = [l for l in sel_cap_layers if l in idx_map]
            if sel_cap_layers:
                cap_xn_slices = [[idx_map[l] * layer_dim, (idx_map[l] + 1) * layer_dim] for l in sel_cap_layers]
                print(f"[CAP-CTX] Selected source layers {sel_cap_layers} -> slices={cap_xn_slices}", flush=True)
            else:
                n_sl = max(1, min(len(layers), int(args.cap_xn_layers)))
                s0 = (len(layers) - n_sl) * layer_dim
                s1 = len(layers) * layer_dim
                cap_xn_slice = [s0, s1]
        tr_ctx = build_cap_contexts(
            tr_seqs, oof_bases, tr_refined, ridge,
            cap_input=args.cap_input, cap_xn_slice=cap_xn_slice, cap_xn_slices=cap_xn_slices, emb_dim=emb_dim,
        )
        te_ctx = build_cap_contexts(
            te_seqs, te_bases, te_refined, ridge,
            cap_input=args.cap_input, cap_xn_slice=cap_xn_slice, cap_xn_slices=cap_xn_slices, emb_dim=emb_dim,
        )
        cap_net, cap_mean, cap_std, ref_cap_mean, c_st = train_cap_resampler(
            tr_seqs,
            te_seqs,
            tr_ctx,
            te_ctx,
            prefix_out=prefix_out,
            cap_mode=args.cap_mode,
            d_model=args.cap_d_model,
            n_layers=args.cap_layers,
            n_heads=args.cap_heads,
            dropout=args.cap_dropout,
            weight_decay=args.cap_wd,
            cross_rope=args.cap_cross_rope,
            qk_norm=args.qk_norm,
            norm_type=args.norm_type,
            layerscale_init=args.layerscale_init,
            per_slot_std=args.cap_per_slot_std,
            ema_decay=args.ema_decay,
            epochs=args.cap_epochs,
            batch_size=args.cap_batch_size,
            lr=args.cap_lr,
            cap_dit=cap_dit,
            refiner=refiner,
            dit_loss_mode=args.dit_loss_mode,
            dit_loss_weight=dit_lw,
        )
        del tr_ctx
    else:
        print("[CAP-SKIP] Shipping FP32 cap_mean only (0 MB QueryResampler).", flush=True)

    # Final end-to-end joint evaluation through exact 2-layer MingContextRefinerReader
    joint_eval = {}
    if refiner is not None:
        m_out_c, s_out_c = ridge["mean_out"].float(), ridge["std_out"].float()
        te_pred_dir = [r.float() * s_out_c + m_out_c for r in te_refined]
        if cap_net is not None and args.cap_mode == "direct":
            cap_net.eval()
            preds_c = []
            cm_g = cap_mean.float().cuda().unsqueeze(0)
            cs_g = (cap_std.float() * float(args.cap_residual_scale)).cuda()
            with torch.no_grad():
                for i in range(0, len(te_seqs), args.cap_batch_size):
                    sub_ctx = te_ctx[i : i + args.cap_batch_size]
                    Lm = max(c.shape[0] for c in sub_ctx)
                    C = torch.zeros(len(sub_ctx), Lm, sub_ctx[0].shape[-1], dtype=torch.bfloat16, device="cuda")
                    vm = torch.zeros(len(sub_ctx), Lm, dtype=torch.bool, device="cuda")
                    for bi, c in enumerate(sub_ctx):
                        C[bi, : c.shape[0]] = c
                        vm[bi, : c.shape[0]] = True
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        d_c = cap_net(C, valid_mask=vm)
                    preds_c.append((d_c.float() * cs_g + cm_g).cpu())
            te_pred_cap = torch.cat(preds_c, 0)
        else:
            te_pred_cap = cap_mean.float().unsqueeze(0).expand(len(te_seqs), -1, -1)
        joint_eval = eval_joint_ming_refiner(
            refiner, te_seqs, te_pred_dir, te_pred_cap, prefix_out, ref_cap_mean=ref_cap_mean, batch_size=args.direct_batch_size
        )
        print(
            f"[FINAL E2E REFINER] ALL r2={joint_eval['refiner_all_r2']:+.4f} cos={joint_eval['refiner_all_cos']:.4f} | "
            f"TYPO r2={joint_eval['refiner_typo_r2']:+.4f} cos={joint_eval['refiner_typo_cos']:.4f} | "
            f"CAP q_r2={joint_eval['refiner_cap_q_r2']:+.4f} q_cos={joint_eval['refiner_cap_q_cos']:.4f}",
            flush=True,
        )

    out_path = os.path.join(args.out_dir, f"{args.out_prefix}.safetensors")
    metrics_extra = {
        "n_train_prompts": len(tr_seqs),
        "n_test_prompts": len(te_seqs),
        "ridge_mode": args.ridge_mode,
        "dit_loss_mode": args.dit_loss_mode,
        "dit_loss_weight": dit_lw,
        "cos_test": round(d_st["all_cos"], 6),
        "r2_test": round(d_st["all_r2"], 6),
        "typo_cos_test": round(d_st["typo_cos"], 6),
        "typo_r2_test": round(d_st["typo_r2"], 6),
        "dit_typo_r2_test": round(d_st["dit_typo_r2"], 6),
        "refiner_all_r2_test": round(joint_eval.get("refiner_all_r2", d_st["refiner_all_r2"]), 6),
        "refiner_typo_r2_test": round(joint_eval.get("refiner_typo_r2", d_st["refiner_typo_r2"]), 6),
        "refiner_typo_cos_test": round(joint_eval.get("refiner_typo_cos", d_st["refiner_typo_cos"]), 6),
        "cap_skip": str(bool(args.cap_skip)),
        "cap_q_r2_test": round(c_st["q_r2"], 6),
        "cap_q_cos_test": round(c_st["q_cos"], 6),
        "cap_dit_q_r2_test": round(c_st["dit_q_r2"], 6),
        "refiner_cap_q_r2_test": round(joint_eval.get("refiner_cap_q_r2", c_st["refiner_cap_q_r2"]), 6),
    }
    size_mb = save_ming_adapter(
        out_path,
        ridge,
        prefix_out,
        suffix_ids,
        clamp_lo,
        clamp_hi,
        layers,
        args.ming_te,
        args.source_model,
        metrics_extra,
        direct_net=direct_net,
        seq_input=args.seq_input,
        cap_net=cap_net,
        cap_mean=cap_mean,
        cap_std=cap_std,
        cap_mode=args.cap_mode,
        cap_input=args.cap_input,
        cap_xn_slice=cap_xn_slice,
        cap_xn_slices=cap_xn_slices,
        cap_residual_scale=args.cap_residual_scale,
        empty_cap_out=empty_cap_out,
        empty_direct_out=empty_direct_out,
        emb_dim=emb_dim,
        source_file=args.source_file,
        source_sha256=args.source_sha256,
    )
    summary_path = os.path.join(args.out_dir, f"{args.out_prefix}_metrics.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "adapter_path": out_path,
                "size_mb": round(size_mb, 2),
                "layers": layers,
                "args": vars(args),
                "ridge": {
                    "block_lambdas": ridge.get("block_lambdas"),
                    "cos": ridge["cos"],
                    "r2": ridge["r2"],
                    "typo_cos": ridge["typo_cos"],
                    "typo_r2": ridge["typo_r2"],
                    "low_rank": ridge_lr_stats,
                },
                "direct": d_st,
                "cap": c_st,
                "joint_refiner": joint_eval,
            },
            f,
            indent=2,
        )
    print(f"[METRICS] Wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
