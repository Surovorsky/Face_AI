"""PyTorch (.pt) -> ONNX (+ json с cfg) и проверка расхождения. ONNX Runtime на CUDA обычно в 2–5 раз быстрее
eager-PyTorch на батче 1; для максимума: pip install onnxruntime-gpu и переменная FACEAI_TRT=1 (TensorRT, FP16).
  python export_onnx.py            # все модели из models/*.pt"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from faceai.config import MODELS_DIR
from faceai.models import load_ckpt

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=[str(p) for p in MODELS_DIR.glob("*.pt")])
    a = ap.parse_args()
    import onnxruntime as ort
    for p in a.models:
        p = Path(p)
        try:
            m, cfg = load_ckpt(p, "cpu")
        except Exception as e:
            print(f"пропуск {p.name}: {e}"); continue
        size = cfg.get("size", 112); x = torch.randn(2, 3, size, size)
        n_out = len(m(x)) if isinstance(m(x), tuple) else 1
        names = [f"out{i}" for i in range(n_out)]
        onnx_path = p.with_suffix(".onnx")
        kw = dict(input_names=["input"], output_names=names, opset_version=17,
                  dynamic_axes={"input": {0: "batch"}, **{n: {0: "batch"} for n in names}})
        try:
            torch.onnx.export(m, x, str(onnx_path), dynamo=False, **kw)     # стабильный экспортёр
        except TypeError:
            torch.onnx.export(m, x, str(onnx_path), **kw)                    # старый torch без аргумента dynamo
        p.with_suffix(".json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ref = m(x); ref = ref if isinstance(ref, tuple) else (ref,)
        got = sess.run(None, {"input": x.numpy()})
        diff = max(float(np.abs(r.detach().numpy() - g).max()) for r, g in zip(ref, got))
        print(f"{p.name} -> {onnx_path.name}: max|torch-onnx| = {diff:.2e} {'OK' if diff < 1e-3 else 'ПРОВЕРЬ!'}")
