"""Diagnostic: time each step of the HuBERT-ECG load to find where it hangs. Offline forced in-process.
CPU (isolates import/download/build from the CUDA move). Run: sbatch code/hpc/run_cpu.slurm embed/diag_hubert.py
"""
import os, time
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
t = time.time()
def mark(s): print(f"[{time.time()-t:6.1f}s] {s}", flush=True)

mark("start")
from huggingface_hub import hf_hub_download; mark("import huggingface_hub")
from safetensors.torch import load_file; mark("import safetensors")
from transformers import HubertConfig, HubertModel; mark("import transformers")
import json
cfg_p = hf_hub_download("Edoardo-BS/hubert-ecg-base", "config.json", local_files_only=True); mark("locate config.json")
cfg_d = json.load(open(cfg_p)); cfg_d.pop("model_type", None)
cfg = HubertConfig(**{k: v for k, v in cfg_d.items() if k in HubertConfig().to_dict()}); mark("build config")
model = HubertModel(cfg); mark("build HubertModel")
sd_p = hf_hub_download("Edoardo-BS/hubert-ecg-base", "model.safetensors", local_files_only=True); mark("locate safetensors")
sd = load_file(sd_p); mark(f"load_file ({len(sd)} tensors)")
sd = {k: v for k, v in sd.items() if not (k.startswith("final_proj") or k.startswith("label_embedding"))}
miss, unexp = model.load_state_dict(sd, strict=False)
real_missing = [m for m in miss if "masked_spec_embed" not in m]
mark(f"load_state_dict: missing(non-mask)={len(real_missing)} unexpected={len(unexp)}")
import numpy as np, torch
x = torch.tensor(np.zeros((2, 6000), np.float32))
out = model.eval()(input_values=x).last_hidden_state; mark(f"forward ok, hidden dim={out.shape[-1]}")
print("DIAG OK", flush=True)
