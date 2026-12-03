"""Adapter loader and projection math for Universal Conditioner.

Projection file format, standardized linear/MLP projection math, and token-0 attention-sink
handling follow ComfyUI-ClipProj by nicolab28 (MIT, see NOTICE and LICENSES/ClipProj-MIT.txt),
extended with multi-layer sequence refinement (`seq.`), direct target-embedding skip
(`seq_input="base_plus_emb"`), split-offset embeddings, and per-channel clamps.
"""

import json
import os

import torch

try:
    from . import seq_connector
except ImportError:
    import seq_connector

FOLDER = "universal_conditioner"
FALLBACK_FOLDER = "clip_projections"

META_TYPES = {
    "tap": int,
    "d_in": int,
    "d_out": int,
    "rank": int,
    "rank_vis": int,
    "target_embed_dim": int,
    "n_train_prompts": int,
    "n_train_tokens": int,
    "lambda": float,
    "dit_loss_weight": float,
    "cos_test": float,
    "r2_test": float,
}

_CACHE = {}


def register_folder():
    """Register models/universal_conditioner (with fallback read from models/clip_projections)."""
    import folder_paths

    primary = os.path.join(folder_paths.models_dir, FOLDER)
    fallback = os.path.join(folder_paths.models_dir, FALLBACK_FOLDER)
    try:
        os.makedirs(primary, exist_ok=True)
    except OSError:
        pass
    dirs = [primary]
    if os.path.isdir(fallback):
        dirs.append(fallback)
    known = folder_paths.folder_names_and_paths.get(FOLDER)
    if known is None:
        folder_paths.folder_names_and_paths[FOLDER] = (dirs, {".safetensors"})
    else:
        for d in dirs:
            if d not in known[0]:
                known[0].append(d)


def list_adapters():
    """Return sorted .safetensors adapter filenames across registered adapter directories."""
    import folder_paths

    register_folder()
    try:
        names = [
            f for f in folder_paths.get_filename_list(FOLDER)
            if f.lower().endswith(".safetensors")
        ]
        return sorted(set(names), key=str.lower)
    except Exception:
        return []


def resolve_adapter_path(name):
    """Resolve an adapter filename or explicit filesystem path."""
    if os.path.isfile(name):
        return name
    import folder_paths

    register_folder()
    return folder_paths.get_full_path_or_raise(FOLDER, name)


def load_projection(path):
    """Load an adapter's tensors and metadata, cached by path and mtime."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    key = (path, os.path.getmtime(path))
    if key in _CACHE:
        return _CACHE[key]
    data = load_file(path)
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
    for k, v in meta.items():
        cast = META_TYPES.get(k)
        try:
            data[k] = cast(v) if cast else v
        except (TypeError, ValueError):
            data[k] = v
    for k in ("mean_in", "std_in", "mean_out", "std_out", "tap"):
        if k not in data:
            raise KeyError(
                "%s is missing '%s': not a valid adapter file or incomplete download"
                % (os.path.basename(path), k)
            )
    for k in (
        "W", "W_u", "W_v", "mean_in", "std_in", "mean_out", "std_out",
        "clamp_lo", "clamp_hi", "prefix_out", "cap_mean", "cap_std",
        "empty_cap_out", "empty_direct_out",
    ):
        if k in data:
            data[k] = data[k].float()
    if ("W_u" in data) != ("W_v" in data):
        raise KeyError("%s has only one of 'W_u'/'W_v': incomplete factorized adapter" % os.path.basename(path))
    has_linear = ("W" in data) or ("W_u" in data and "W_v" in data)
    if not has_linear and not any(k.startswith(("mlp.", "seq.")) for k in data):
        raise ValueError("%s has neither a linear matrix nor a residual network" % os.path.basename(path))
    if len(_CACHE) >= 4:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = data
    return data


def build_residual(proj, device):
    """Build an optional GELU MLP residual stored as mlp.N.weight / mlp.N.bias."""
    layers = sorted({int(k.split(".")[1]) for k in proj if k.startswith("mlp.")})
    if not layers:
        return None
    dtype = proj["mlp.%d.weight" % layers[0]].dtype
    modules = []
    for n, i in enumerate(layers):
        w = proj["mlp.%d.weight" % i]
        lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=("mlp.%d.bias" % i) in proj)
        lin.weight.data = w.to(device=device, dtype=dtype)
        if lin.bias is not None:
            lin.bias.data = proj["mlp.%d.bias" % i].to(device=device, dtype=dtype)
        modules.append(lin)
        if n < len(layers) - 1:
            modules.append(torch.nn.GELU())
    net = torch.nn.Sequential(*modules).to(device=device, dtype=dtype)
    net.train(False)
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def _ensure_cache(h, proj, cache):
    dev = h.device
    if cache.get("device") != dev:
        cache.clear()
        cache["device"] = dev
    if "p" not in cache:
        width = proj["mean_in"].shape[0]
        if h.shape[-1] != width:
            raise ValueError(
                "Adapter expects input width %d, got %d" % (width, h.shape[-1])
            )
        cache["p"] = {
            k: proj[k].to(dev)
            for k in (
                "W", "W_u", "W_v", "mean_in", "std_in", "mean_out", "std_out",
                "clamp_lo", "clamp_hi", "prefix_out", "cap_mean", "cap_std",
            )
            if k in proj
        }
        cache["mlp"] = build_residual(proj, dev)
        cache["seq"] = seq_connector.build_from_projection(proj, dev)
        cache["cap"] = seq_connector.build_resampler_from_projection(proj, dev, prefix="cap.")
    return dev, cache["p"]


def _project_core(h, proj, cache, valid_mask=None, split_pos=None, split_len=None):
    """Internal projection returning (cond [B, L_out, d_out], yn_base [B, L, d_out], yn_final [B, L, d_out])."""
    dev, p = _ensure_cache(h, proj, cache)
    xn = (h.float() - p["mean_in"]) / p["std_in"]
    if "W" in p:
        yn_base = xn @ p["W"]
    elif "W_u" in p and "W_v" in p:
        yn_base = (xn @ p["W_u"]) @ p["W_v"]
    else:
        yn_base = None
    yn = yn_base

    net = cache.get("mlp")
    if net is not None:
        out = net(xn.to(net[0].weight.dtype)).float()
        yn = out if yn is None else yn + out

    snet = cache.get("seq")
    sink = proj.get("sink_out")
    if snet is not None:
        s_dtype = snet.in_proj.weight.dtype
        seq_in_mode = proj.get("seq_input")
        if seq_in_mode == "base_plus_emb":
            if yn is None:
                raise ValueError("seq_input='base_plus_emb' requires a base linear matrix W")
            d_emb = int(proj.get("target_embed_dim") or yn.shape[-1])
            s_in = torch.cat([yn, xn[..., -d_emb:]], dim=-1)
        elif seq_in_mode == "base":
            s_in = yn
        else:
            s_in = xn

        vm = valid_mask.to(device=dev, dtype=torch.bool) if valid_mask is not None else None
        if vm is not None:
            s_in = s_in * vm.unsqueeze(-1).to(s_in.dtype)

        sp = split_pos.to(device=dev, dtype=torch.long) if split_pos is not None else None
        sl = split_len.to(device=dev, dtype=torch.long) if split_len is not None else None
        if vm is not None and sp is not None and sl is not None:
            sp = sp * vm.long()
            sl = sl * vm.long()

        if sink is not None and s_in.shape[1] > 1:
            vm_sub = vm[:, 1:] if vm is not None else None
            sp_sub = sp[:, 1:] if sp is not None else None
            sl_sub = sl[:, 1:] if sl is not None else None
            out_sub = snet(
                s_in[:, 1:].to(s_dtype),
                valid_mask=vm_sub,
                split_pos=sp_sub,
                split_len=sl_sub,
            ).float()
            if yn is None:
                yn = torch.zeros(
                    (s_in.shape[0], s_in.shape[1], out_sub.shape[-1]),
                    device=s_in.device,
                    dtype=torch.float32,
                )
                yn[:, 1:] = out_sub
            else:
                yn = yn.clone()
                yn[:, 1:] = yn[:, 1:] + out_sub
        else:
            out = snet(
                s_in.to(s_dtype),
                valid_mask=vm,
                split_pos=sp,
                split_len=sl,
            ).float()
            yn = out if yn is None else yn + out

    cond = yn * p["std_out"] + p["mean_out"]
    if "clamp_lo" in p and "clamp_hi" in p:
        cond = torch.clamp(cond, min=p["clamp_lo"], max=p["clamp_hi"])
    if sink is not None and cond.shape[1] > 0:
        cond[:, 0] = sink.to(device=cond.device, dtype=cond.dtype)
    if "prefix_out" in p:
        pref = p["prefix_out"].to(device=cond.device, dtype=cond.dtype)
        if pref.dim() == 2:
            pref = pref.unsqueeze(0)
        cond = torch.cat([pref.expand(cond.shape[0], -1, -1), cond], dim=1)
    return cond, yn_base, yn, xn


def project(h, proj, cache, valid_mask=None, split_pos=None, split_len=None):
    """Map source hidden states [B, seq, d_in] into target conditioning [B, seq(+prefix), d_out].

    Optional `valid_mask` ([B, seq] bool) zeroes masked slots (e.g. ref2va vision gaps)
    after standardization so Conv1D and attention never bleed across masked spans.
    Optional `split_pos` / `split_len` ([B, seq] long) supply 1:N unpack indices when the
    sequence connector was trained with `use_split_emb=True`.
    """
    cond, _, _, _ = _project_core(h, proj, cache, valid_mask=valid_mask, split_pos=split_pos, split_len=split_len)
    return cond


def _build_cap_context(cap_in_mode, yn_base, yn_final, xn, proj):
    if cap_in_mode == "base" and yn_base is not None:
        return yn_base
    if cap_in_mode == "refined_plus_emb":
        d_emb = int(proj.get("target_embed_dim") or yn_final.shape[-1])
        return torch.cat([yn_final, xn[..., -d_emb:]], dim=-1)
    if cap_in_mode in ("refined_plus_xn_slice", "xn_slice"):
        raw_sls = proj.get("cap_xn_slices")
        if raw_sls is not None:
            sls = json.loads(raw_sls) if isinstance(raw_sls, str) else raw_sls
            x_sl = torch.cat([xn[..., int(s0):int(s1)] for s0, s1 in sls], dim=-1)
        else:
            raw_sl = proj.get("cap_xn_slice")
            sl = json.loads(raw_sl) if isinstance(raw_sl, str) else raw_sl
            if not sl or len(sl) != 2:
                raise ValueError("cap_input=%r requires 'cap_xn_slice' or 'cap_xn_slices' metadata" % (cap_in_mode,))
            x_sl = xn[..., int(sl[0]):int(sl[1])]
        return x_sl if cap_in_mode == "xn_slice" else torch.cat([yn_final, x_sl], dim=-1)
    if cap_in_mode == "refined_plus_xn":
        return torch.cat([yn_final, xn], dim=-1)
    return yn_final


def project_ming_dual(h, proj, cache, valid_mask=None, split_pos=None, split_len=None):
    """Project source hidden states into Ming Image 0.2 Design's dual streams: (cap_out, direct_context).

    `cap_out` is either `[B, 256, 2560]` (`cap_mode="direct"`, self-contained) or `[B, 256, 2048]`
    (`cap_mode="pre_conn"`, to be passed through MingConnector).
    `direct_context` is `[B, L_prefix + L_var, 3840]` with optional exact `prefix_out` prepended.
    """
    direct_cond, yn_base, yn_final, xn = _project_core(
        h, proj, cache, valid_mask=valid_mask, split_pos=split_pos, split_len=split_len
    )
    p = cache["p"]
    cnet = cache.get("cap")
    if cnet is None:
        if "cap_mean" not in p:
            raise ValueError("Ming adapter has neither 'cap.' resampler weights nor 'cap_mean'")
        cm = p["cap_mean"]
        if cm.dim() == 2:
            cm = cm.unsqueeze(0)
        cap_out = cm.expand(h.shape[0], -1, -1).contiguous()
        return cap_out, direct_cond

    cap_in_mode = str(proj.get("cap_input", "refined")).strip()
    ctx = _build_cap_context(cap_in_mode, yn_base, yn_final, xn, proj)
    c_dtype = cnet.ctx_proj.weight.dtype
    vm = valid_mask.to(device=ctx.device, dtype=torch.bool) if valid_mask is not None else None
    delta = cnet(ctx.to(c_dtype), valid_mask=vm).float()
    if "cap_std" in p:
        delta = delta * p["cap_std"]
    if "cap_mean" in p:
        cm = p["cap_mean"]
        if cm.dim() == 2:
            cm = cm.unsqueeze(0)
        cap_out = delta + cm
    else:
        cap_out = delta
    return cap_out, direct_cond
