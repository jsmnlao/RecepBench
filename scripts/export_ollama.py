"""Merge an MLX LoRA adapter into the original bf16 Hugging Face weights and import it into Ollama.

Only LoRA-targeted weights change (W += scale * (A @ B).T); every other tensor is copied byte for
byte. The Ollama model reuses the stock model's template and parameters, and is quantized like the
stock tag, so the benchmark compares like with like.

    python scripts/export_ollama.py --adapter ckpt/sft-gemma4-e4b --model google/gemma-4-E4B-it \
        --ollama-base gemma4:e4b --name sft-gemma4-e4b
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download

p = argparse.ArgumentParser()
p.add_argument("--adapter", required=True, help="Training --out dir (adapters.safetensors)")
p.add_argument("--model", required=True, help="Hugging Face ID the adapter was trained on")
p.add_argument("--ollama-base", required=True, help="Stock Ollama tag to copy, e.g. gemma4:e4b")
p.add_argument("--name", required=True, help="Name for the new Ollama model")
p.add_argument("--quantize", help="Defaults to the stock tag's quantization, e.g. nvfp4")
a = p.parse_args()

# Elementwise adds and rank-16 matmuls: the CPU is fast enough, and it avoids Metal timing out
# on one huge command buffer when a 16 GB shard is evaluated at once.
mx.set_default_device(mx.cpu)
adapter = Path(a.adapter)
scale = json.loads((adapter / "adapter_config.json").read_text())["lora_parameters"]["scale"]
lora = mx.load(str(adapter / "adapters.safetensors"))
base = Path(snapshot_download(a.model))
out = adapter / "merged"
out.mkdir(exist_ok=True)

# Map each adapted module to its Hugging Face weight key by the path from "layers." on,
# skipping non-text towers and Qwen's multi-token-prediction layers.
index = base / "model.safetensors.index.json"
if index.exists():
    weight_map = json.loads(index.read_text())["weight_map"]
else:  # single-file checkpoint
    weight_map = dict.fromkeys(mx.load(str(base / "model.safetensors")), "model.safetensors")
skip = ("vision", "visual", "audio", "mtp.")
text_keys = [k for k in weight_map if not any(t in k for t in skip)]
deltas = {}
for key in (k for k in lora if k.endswith(".lora_a")):
    module = key.removesuffix(".lora_a")
    tail = module[module.index("layers.") :] + ".weight"
    matches = [k for k in text_keys if k.endswith("." + tail)]
    if len(matches) != 1:
        raise SystemExit(f"{module}: expected one base weight ending in {tail}, found {matches}")
    A, B = lora[key].astype(mx.float32), lora[module + ".lora_b"].astype(mx.float32)
    deltas[matches[0]] = scale * (A @ B).T

for shard in sorted(set(weight_map.values())):
    tensors = mx.load(str(base / shard))
    for k in tensors.keys() & deltas.keys():
        w = tensors[k]
        if w.shape != deltas[k].shape:
            raise SystemExit(f"{k}: base shape {w.shape} != LoRA delta shape {deltas[k].shape}")
        tensors[k] = (w.astype(mx.float32) + deltas.pop(k)).astype(w.dtype)
    mx.save_safetensors(str(out / shard), tensors, metadata={"format": "pt"})
if deltas:
    raise SystemExit(f"LoRA weights not found in any shard: {list(deltas)}")
for f in base.iterdir():
    if f.is_file() and not f.name.endswith(".safetensors"):
        (out / f.name).unlink(missing_ok=True)
        shutil.copyfile(f, out / f.name)  # contents only; the HF cache files are read-only
print(f"Merged {sum(k.endswith('.lora_a') for k in lora)} LoRA modules into {out}")


def ollama(*args):
    return subprocess.run(["ollama", *args], check=True, capture_output=True, text=True).stdout


modelfile = [ln for ln in ollama("show", "--modelfile", a.ollama_base).splitlines()
             if not ln.startswith(("FROM ", "#"))]
(out / "Modelfile").write_text(f"FROM {out.resolve()}\n" + "\n".join(modelfile) + "\n")
info = [ln.split() for ln in ollama("show", a.ollama_base).splitlines()]
quant = a.quantize or next(f[1] for f in info if f[:1] == ["quantization"])
cmd = ["ollama", "create", a.name, "--quantize", quant, "-f", str(out / "Modelfile")]
subprocess.run(cmd, check=True)
