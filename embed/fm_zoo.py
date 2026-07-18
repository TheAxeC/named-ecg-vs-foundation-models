"""B1 - generic ECG foundation-model registry. Each FM is a plugin with the SAME interface so the
extractor and analyses are FM-agnostic:

  load(offline)      -> (model, device); loads weights, VERIFIES a clean load (asserts no unexpected
                        missing tensors), prints the missing/unexpected counts.
  prep(sig)          -> one model input array from a canonical (5000, 12) float32 mV trace @ 500 Hz
                        (each FM has its OWN input contract - sampling rate, layout, normalization).
  forward(model, X, device) -> (n, dim) embeddings for a batch X = np.stack(prepped).

Registered:
  ecgfounder  : Net1D CNN, 12 x 5000 @ 500 Hz, global z-score, 1024-d  (PKUDigitalHealth/ECGFounder)
  hubert_ecg  : stock transformers.HubertModel, first 5 s decimated to 100 Hz, 12 leads flattened
                LEAD-MAJOR into a 6000-vector, per-record z-norm, mean-pooled hidden state
                (Edoardo-BS/hubert-ecg-base; recipe faithful to hubert_ecg/dataset.py encode path)

Add an FM by appending one entry to FMS.
"""
from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np
import torch
from scipy.signal import resample_poly, resample


# ---------------- ECGFounder ----------------
def _ecgfounder_load(offline):
    from embed.extract import load_ecgfounder
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return load_ecgfounder(offline=offline).to(dev), dev


def _ecgfounder_prep(sig):
    s = sig[:5000, :12].T.astype(np.float32)                        # (12, 5000)
    if s.shape[1] < 5000:
        s = np.pad(s, ((0, 0), (0, 5000 - s.shape[1])))
    return (s - s.mean()) / (s.std() + 1e-8)                         # global z-score


@torch.no_grad()
def _ecgfounder_forward(model, X, device):
    _, feat = model(torch.tensor(X).to(device))
    return feat.cpu().numpy()


# ---------------- HuBERT-ECG ----------------
_HUBERT_REPO = "Edoardo-BS/hubert-ecg-base"
_HZ, _SEC = 100, 5                                                  # decimate to 100 Hz, first 5 s
_LEAD_LEN = _HZ * _SEC                                              # 500 samples/lead
_INPUT_LEN = 12 * _LEAD_LEN                                         # 6000, lead-major


def _hubert_load(offline):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import HubertConfig, HubertModel
    cfg_d = json.load(open(hf_hub_download(_HUBERT_REPO, "config.json", local_files_only=offline)))
    cfg_d.pop("model_type", None)                                   # drop hubert_ecg custom type
    cfg = HubertConfig(**{k: v for k, v in cfg_d.items() if k in HubertConfig().to_dict()})
    model = HubertModel(cfg)
    sd = load_file(hf_hub_download(_HUBERT_REPO, "model.safetensors", local_files_only=offline))
    sd = {k: v for k, v in sd.items() if not (k.startswith("final_proj") or k.startswith("label_embedding"))}
    miss, unexp = model.load_state_dict(sd, strict=False)
    real_missing = [m for m in miss if "masked_spec_embed" not in m]  # masked_spec_embed is a pretraining-only buffer
    print(f"HuBERT-ECG loaded ({_HUBERT_REPO}): {len(sd)} tensors, "
          f"missing(non-mask)={len(real_missing)}, unexpected={len(unexp)}", flush=True)
    assert not real_missing, f"HuBERT-ECG weights failed to load (missing non-mask: {real_missing[:5]})"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(dev).eval(), dev


def _hubert_prep(sig):
    x = resample_poly(sig[:, :12].astype(np.float32), 1, 5, axis=0)   # 500 Hz -> 100 Hz
    x = x[:_LEAD_LEN]                                                 # first 5 s
    if x.shape[0] < _LEAD_LEN:
        x = np.pad(x, ((0, _LEAD_LEN - x.shape[0]), (0, 0)))
    x = x.T.reshape(-1)                                              # lead-major flatten -> (6000,)
    return ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float32)


@torch.no_grad()
def _hubert_forward(model, X, device):
    out = model(input_values=torch.tensor(X).to(device)).last_hidden_state    # (B, frames, dim)
    return out.mean(1).cpu().numpy()


# ---------------- ECG-JEPA ----------------
# Vendored encoder (embed/vendor/ecg_jepa/, timm shimmed). Input contract from the repo's ecg_data.py:
# 8 leads I,II,V1-V6 (canonical idx below), resampled 500->250 Hz to 2500 samples, raw mV (NO norm).
_JEPA_DIR = str(Path(__file__).resolve().parent / "vendor" / "ecg_jepa")
_JEPA_CKPT = os.path.expanduser("~/models/ecg-readable-substrate/ecgjepa_multiblock_epoch100.pth")
_JEPA_LEADS = [0, 1, 6, 7, 8, 9, 10, 11]              # I, II, V1, V2, V3, V4, V5, V6 in CANONICAL_LEADS order


def _jepa_load(offline):
    import sys
    if _JEPA_DIR not in sys.path:
        sys.path.insert(0, _JEPA_DIR)
    from models import load_encoder
    enc, dim = load_encoder(_JEPA_CKPT)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"ECG-JEPA loaded (multiblock): encoder dim {dim}, 8 leads", flush=True)
    return enc.to(dev).eval(), dev


def _jepa_prep(sig):
    x = resample(sig[:, _JEPA_LEADS], 2500, axis=0)   # (5000,8) 500Hz -> (2500,8) 250Hz, raw mV
    return x.T.astype(np.float32)                     # (8, 2500)


@torch.no_grad()
def _jepa_forward(model, X, device):
    return model.representation(torch.tensor(X).to(device)).cpu().numpy()


# ---------------- xECG ----------------
# Vendored xECG.py (embed/vendor/xecg/, PyTorchModelHubMixin) + xlstm 2.0.4 (needs the dedicated py3.13
# env ecgrs_xecg_env). Input contract from config.json: 12 leads CANONICAL order, 100 Hz, samples divisible
# by patch_size 25 -> 1000 samples (10 s), NO norm; forward returns (cls, patches) with cls = avg-pooled 1024-d.
_XECG_DIR = str(Path(__file__).resolve().parent / "vendor" / "xecg")
_XECG_REPO = "riccardolunelli/xECG_base_model_v1"


def _xecg_load(offline):
    # The checkpoint was trained with the sLSTM CUDA backend; we run the vanilla (pure-torch) backend
    # (no nvcc/GPU-kernel compile) and transpose the sLSTM recurrent kernels to the vanilla layout
    # ([4,256,1024] cuda -> [4,1024,256] vanilla). Verified: 0 missing/unexpected, finite embeddings.
    import sys, json
    from safetensors.torch import load_file
    from huggingface_hub import hf_hub_download
    if _XECG_DIR not in sys.path:
        sys.path.insert(0, _XECG_DIR)
    from xECG import xECG
    cfg = json.load(open(hf_hub_download(_XECG_REPO, "config.json", local_files_only=offline)))
    model = xECG(cls_type=cfg["cls_type"], config=cfg)
    sd = load_file(hf_hub_download(_XECG_REPO, "model.safetensors", local_files_only=offline))
    nt = 0
    for k in list(sd):
        if "_recurrent_kernel_" in k and sd[k].ndim == 3:
            sd[k] = sd[k].transpose(1, 2).contiguous(); nt += 1
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert not miss and not unexp, f"xECG load failed: missing {miss[:3]} unexpected {unexp[:3]}"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"xECG loaded ({_XECG_REPO}): {len(sd)} tensors, {nt} sLSTM kernels transposed, 0 missing/unexpected", flush=True)
    return model.to(dev).eval(), dev


def _xecg_prep(sig):
    x = resample(sig[:, :12], 1000, axis=0)          # (5000,12) 500Hz -> (1000,12) 100Hz, canonical, raw mV
    return x.astype(np.float32)                       # (1000, 12)  (model permutes internally for the conv)


@torch.no_grad()
def _xecg_forward(model, X, device):
    cls, _ = model(torch.tensor(X).to(device))       # X (B,1000,12) -> cls (B,1024)
    return cls.cpu().numpy()


# ---------------- ECG-FM (fairseq_signals wav2vec2_cmsc) ----------------
# Base pretrained encoder (W2V+CMSC+RLM, 90.9M, wav2vec 2.0). Input contract from the ECG-FM
# infer_quickstart notebook: 12 leads CANONICAL order (I,II,III,aVR,aVL,aVF,V1-V6 = our cache order),
# 500 Hz, 2500 samples (5 s), per-recording z-score (Standardize). encoder_embed_dim 768; embedding =
# mean-pool of the encoder output over non-zero tokens. LEAKS MIMIC (pretrained on MIMIC-IV-ECG +
# PhysioNet-2021). Needs the dedicated fairseq env (ecgrs_ecgfm_env, torch 1.13.1) -> run_ecgfm_gpu.slurm.
# Compat shim: the checkpoint saved the positional conv with the OLD weight_norm (weight_g/weight_v keys);
# fairseq_signals master calls the torch>=2.1 nn.utils.parametrizations.weight_norm (absent in 1.13.1) -
# alias the old API into that namespace (same param names, so the checkpoint loads clean).
_ECGFM_CKPT = os.path.expanduser("~/models/ecg-readable-substrate/mimic_iv_ecg_physionet_pretrained.pt")
_ECGFM_N = 2500                                                    # 5 s @ 500 Hz


def _ecgfm_load(offline):
    import torch.nn.utils as _u
    import torch.nn.utils.parametrizations as _para
    if not hasattr(_para, "weight_norm"):
        _para.weight_norm = _u.weight_norm                        # torch 1.13.1 shim (ckpt uses weight_g/weight_v)
    from fairseq_signals.models import build_model_from_checkpoint
    model = build_model_from_checkpoint(_ECGFM_CKPT)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"ECG-FM loaded (wav2vec2_cmsc, 768-d): {sum(p.numel() for p in model.parameters())/1e6:.1f}M params", flush=True)
    return model.to(dev).eval(), dev


def _ecgfm_prep(sig):
    x = sig[:_ECGFM_N, :12].T.astype(np.float32)                  # (12, 2500) first 5 s, canonical 12 leads
    if x.shape[1] < _ECGFM_N:
        x = np.pad(x, ((0, 0), (0, _ECGFM_N - x.shape[1])))
    return (x - x.mean()) / (x.std() + 1e-8)                       # per-recording global z-score (Standardize)


@torch.no_grad()
def _ecgfm_forward(model, X, device):
    src = torch.tensor(X).to(device)                              # (B, 12, 2500)
    res = model.extract_features(src, padding_mask=None)
    x = res["x"]                                                  # (B, T', 768)
    denom = (x != 0).sum(1).clamp(min=1)
    return (x.sum(1) / denom).cpu().numpy()                       # mean-pool over non-zero tokens


# ---------------- ST-MEM (spatio-temporal masked ECG modeling ViT, Na et al. ICLR 2024) ----------------
# Vendored ENCODER only (embed/vendor/st_mem/, needs einops). Input contract from the repo's
# configs/downstream/st_mem.yaml eval_transforms (correctness-critical): resample 500->250 Hz, center-crop
# to 2250 samples (9 s), highpass 0.67 Hz THEN lowpass 40 Hz (butter order 5, sosfiltfilt), then Standardize
# globally over (lead, time). forward_encoding mean-pools over leads+patches -> 768-d (num_classes=None ->
# head=Identity, so forward_encoding IS the embedding). Pretrained on Chapman+Ningbo+CODE-15 (arXiv
# 2402.09450) -> LEAKS CODE-15, clean MIMIC. Encoder checkpoint = Google Drive (vuno/ST-MEM README).
_STMEM_DIR = str(Path(__file__).resolve().parent / "vendor" / "st_mem")
_STMEM_CKPT = os.path.expanduser("~/models/ecg-readable-substrate/st_mem_vit_base_encoder.pth")
_STMEM_N = 2250                                                    # seq_len (9 s @ 250 Hz), patch 75 -> 30 patches


def _stmem_load(offline):
    import sys
    if _STMEM_DIR not in sys.path:
        sys.path.insert(0, _STMEM_DIR)
    from st_mem_vit import st_mem_vit_base
    model = st_mem_vit_base(num_leads=12, num_classes=None, seq_len=_STMEM_N, patch_size=75)
    ckpt = torch.load(_STMEM_CKPT, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt.get("encoder", ckpt)) if isinstance(ckpt, dict) else ckpt
    sd = {k: v for k, v in sd.items() if not k.startswith("head.")}    # Identity head - drop any classifier head
    miss, unexp = model.load_state_dict(sd, strict=False)
    real_missing = [m for m in miss if not m.startswith("head.")]
    print(f"ST-MEM loaded (st_mem_vit_base, 768-d): {len(sd)} tensors, "
          f"missing(non-head)={len(real_missing)}, unexpected={len(unexp)}", flush=True)
    assert not real_missing and not unexp, f"ST-MEM load failed: missing {real_missing[:5]} unexpected {unexp[:5]}"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(dev).eval(), dev


def _stmem_prep(sig):
    from scipy.signal import butter, sosfiltfilt
    x = resample(sig[:, :12], 2500, axis=0).T.astype(np.float64)      # (5000,12)500Hz -> (12,2500)250Hz
    s = (x.shape[1] - _STMEM_N) // 2
    x = x[:, s:s + _STMEM_N]                                          # center-crop to 2250
    for cut, bt in [(0.67, "highpass"), (40.0, "lowpass")]:
        x = sosfiltfilt(butter(5, cut, btype=bt, fs=250, output="sos"), x, axis=-1)
    x = np.asarray(x); sd = x.std()
    x = (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)           # global Standardize over (lead, time)
    return x.astype(np.float32)                                       # (12, 2250)


@torch.no_grad()
def _stmem_forward(model, X, device):
    return model.forward_encoding(torch.tensor(X).to(device)).cpu().numpy()   # (B,12,2250) -> (B,768)


FMS = {
    "ecgfounder": dict(load=_ecgfounder_load, prep=_ecgfounder_prep, forward=_ecgfounder_forward),
    "hubert_ecg": dict(load=_hubert_load, prep=_hubert_prep, forward=_hubert_forward),
    "ecg_jepa": dict(load=_jepa_load, prep=_jepa_prep, forward=_jepa_forward),
    "xecg": dict(load=_xecg_load, prep=_xecg_prep, forward=_xecg_forward),
    "ecg_fm": dict(load=_ecgfm_load, prep=_ecgfm_prep, forward=_ecgfm_forward),
    "st_mem": dict(load=_stmem_load, prep=_stmem_prep, forward=_stmem_forward),
}
