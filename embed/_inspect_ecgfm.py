"""Login-node LOAD verify (no data forward): apply the weight_norm shim, build the ECG-FM model from the
checkpoint, confirm it loads clean and exposes extract_features. Throwaway diagnostic."""
import os, traceback
CKPT = os.path.expanduser("~/models/ecg-readable-substrate/mimic_iv_ecg_physionet_pretrained.pt")
try:
    import torch
    import torch.nn.utils as _u, torch.nn.utils.parametrizations as _para
    if not hasattr(_para, "weight_norm"):
        _para.weight_norm = _u.weight_norm
    from fairseq_signals.models import build_model_from_checkpoint
    m = build_model_from_checkpoint(CKPT).eval()
    print("model type:", type(m).__name__, flush=True)
    print("has extract_features:", hasattr(m, "extract_features"), flush=True)
    print("params (M):", round(sum(p.numel() for p in m.parameters()) / 1e6, 1), flush=True)
    # confirm the positional conv loaded with weight_g/weight_v (weight-norm reconstructed)
    pc = dict(m.named_parameters())
    wk = [k for k in pc if "conv_pos" in k]
    print("conv_pos params:", wk, flush=True)
    print("LOAD_OK", flush=True)
except Exception as e:
    print("LOAD_ERR:", repr(e), flush=True)
    traceback.print_exc()
