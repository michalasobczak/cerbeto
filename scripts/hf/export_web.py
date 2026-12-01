"""Step 3: export the Llama-layout model to ONNX with a KV cache, lay out the transformers.js folder, quantize to int8, and compare greedy output of ONNX fp32 / int8 with PyTorch.

    uv run --no-project --python 3.12 --with optimum-onnx --with onnxruntime --with torch python scripts/hf/export_web.py
"""
import shutil, subprocess, sys
from pathlib import Path
from onnxruntime.quantization import QuantType, quantize_dynamic
from optimum.onnxruntime import ORTModelForCausalLM
from transformers import AutoTokenizer, LlamaForCausalLM

HF, ONNX, OUT = Path("/tmp/web/cerbeto_hf"), Path("/tmp/web/onnx_out"), Path("/tmp/web/model")
subprocess.run(["optimum-cli", "export", "onnx", "--model", str(HF), "--task", "text-generation-with-past", str(ONNX)], check=True)
shutil.rmtree(OUT, ignore_errors=True); (OUT / "onnx").mkdir(parents=True)
for f in ["config.json", "generation_config.json"]: shutil.copy(ONNX / f, OUT / f)
for f in HF.glob("*token*"): shutil.copy(f, OUT / f.name)
shutil.copy(ONNX / "model.onnx", OUT / "onnx/model.onnx")
quantize_dynamic(str(OUT / "onnx/model.onnx"), str(OUT / "onnx/model_quantized.onnx"), weight_type=QuantType.QUInt8)


def quantize_shared(path: Path) -> None:
    """A looped core written out unrolled (spec 0021) shares each loop block's weights between K MatMuls; the export keeps
    them once and quantize_dynamic skips shared weights, so they stayed fp32 (312 of 616 MB for big). Each becomes uint8
    (per tensor, as quantize_dynamic does) with one DequantizeLinear in front of its MatMuls (or the Identity nodes that feed them)."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
    m = onnx.load(str(path))
    users = {}
    for n in m.graph.node:
        if n.op_type in ("MatMul", "Identity"):     # the export reaches shared weights through Identity nodes
            for i in n.input:
                users.setdefault(i, []).append(n)
    deq, keep = [], []
    for t in m.graph.initializer:
        if t.data_type != onnx.TensorProto.FLOAT or t.name not in users or np.prod(t.dims) < 1e5:
            keep.append(t); continue
        w = numpy_helper.to_array(t)
        lo, hi = min(float(w.min()), 0.0), max(float(w.max()), 0.0)
        scale = (hi - lo) / 255 or 1.0
        zp = np.uint8(round(-lo / scale))
        q = np.clip(np.round(w / scale) + zp, 0, 255).astype(np.uint8)
        keep += [numpy_helper.from_array(q, t.name + "_u8"), numpy_helper.from_array(np.array(scale, np.float32), t.name + "_u8_scale"),
                 numpy_helper.from_array(np.array(zp, np.uint8), t.name + "_u8_zp")]
        deq.append(helper.make_node("DequantizeLinear", [t.name + "_u8", t.name + "_u8_scale", t.name + "_u8_zp"], [t.name], name=t.name + "_deq"))
    del m.graph.initializer[:]; m.graph.initializer.extend(keep)
    nodes = deq + list(m.graph.node)
    del m.graph.node[:]; m.graph.node.extend(nodes)
    onnx.save(m, str(path))
    print("shared weights to uint8:", len(deq))


quantize_shared(OUT / "onnx/model_quantized.onnx")
for f in sorted(OUT.rglob("*")): print(f, f.stat().st_size // 1024, "KB")

tok = AutoTokenizer.from_pretrained(HF)
ref = LlamaForCausalLM.from_pretrained(HF).eval()
runs = {"fp32": ORTModelForCausalLM.from_pretrained(OUT, subfolder="onnx", file_name="model.onnx", use_cache=True),
        "int8": ORTModelForCausalLM.from_pretrained(OUT, subfolder="onnx", file_name="model_quantized.onnx", use_cache=True)}
for q in ["Tell me a story about a cat.", "What is the opposite of big?", "Hi! What is your name?"]:
    ids = tok("<|eos|><|human|> " + q + "\n<|student|>", return_tensors="pt", add_special_tokens=False).input_ids
    r = ref.generate(ids, max_new_tokens=40, do_sample=False)[0, ids.shape[1]:]
    print("\nQ:", q, "\n  torch:", tok.decode(r, skip_special_tokens=True))
    for name, m in runs.items():
        o = m.generate(ids, max_new_tokens=40, do_sample=False)[0, ids.shape[1]:]
        n = min(len(o), len(r))
        print(f"  {name}: same tokens {int((o[:n] == r[:n]).all())} ·", tok.decode(o, skip_special_tokens=True))
