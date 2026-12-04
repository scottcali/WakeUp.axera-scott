"""Simplify, optimize and INT8-quantize onnx/wakeup_nihaodongxin.onnx.

fp32 onnx -> onnxsim -> onnxoptimizer -> static INT8 (QDQ, per-channel weights)
calibrated on real fbank windows from data/dataset.npz.
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx.external_data_helper import _get_all_tensors
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

ROOT = Path(__file__).resolve().parent
W = 64


def load_fp32(path: Path) -> onnx.ModelProto:
    """Load model; tolerate an external-data file whose name no longer matches."""
    m = onnx.load(str(path), load_external_data=False)
    data_file = path.with_name(path.name + ".data")
    for t in _get_all_tensors(m):
        for e in t.external_data:
            if e.key == "location":
                e.value = data_file.name
    onnx.load_external_data_for_model(m, str(path.parent))
    return m


def windows(dataset: Path, stride: int, limit: int):
    d = np.load(dataset, allow_pickle=True)
    out = []
    for f in d["feats"]:
        f = np.asarray(f, np.float32)  # (T, 26)
        if f.shape[0] < W:
            f = np.pad(f, ((0, W - f.shape[0]), (0, 0)), mode="edge")
        for s in range(0, f.shape[0] - W + 1, stride):
            out.append(f[s:s + W].T[None])  # (1, 26, 64)
    rng = np.random.default_rng(0)
    if len(out) > limit:
        out = [out[i] for i in sorted(rng.choice(len(out), limit, replace=False))]
    return out


class Reader(CalibrationDataReader):
    def __init__(self, wins):
        self.it = iter({"fbank": w} for w in wins)

    def get_next(self):
        return next(self.it, None)


def run(model_bytes, wins):
    s = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(None, {"fbank": w})[0] for w in wins])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=ROOT / "onnx/wakeup_nihaodongxin.onnx")
    ap.add_argument("--outdir", type=Path, default=ROOT / "onnx")
    ap.add_argument("--dataset", type=Path, default=ROOT / "data/dataset.npz")
    ap.add_argument("--calib-windows", type=int, default=500)
    args = ap.parse_args()
    stem = "wakeup_nihaodongxin"

    orig = load_fp32(args.input)

    # 1) simplify
    from onnxsim import simplify
    m, ok = simplify(orig)
    assert ok, "onnxsim check failed"

    # 2) optimize (fuse / eliminate)
    import onnxoptimizer
    m = onnxoptimizer.optimize(m, onnxoptimizer.get_fuse_and_elimination_passes())
    onnx.checker.check_model(m)
    fp32_opt = args.outdir / f"{stem}_sim.onnx"
    onnx.save(m, str(fp32_opt))  # single file, no external data

    # 3) INT8 static quantization (QDQ)
    pre = args.outdir / f"{stem}_pre.onnx"
    quant_pre_process(str(fp32_opt), str(pre), skip_symbolic_shape=True)
    calib = windows(args.dataset, stride=16, limit=args.calib_windows)
    print(f"calibration windows: {len(calib)}")
    int8 = args.outdir / f"{stem}_int8.onnx"
    quantize_static(
        str(pre), str(int8), Reader(calib),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.Percentile,
        extra_options={"CalibPercentile": 99.999, "ActivationSymmetric": False,
                       "WeightSymmetric": True},
    )
    pre.unlink()

    # 4) verify against the original fp32 model on different windows
    test = windows(args.dataset, stride=7, limit=300)
    ref = run(orig.SerializeToString(), test)
    sim = run(fp32_opt.read_bytes(), test)
    q = run(int8.read_bytes(), test)
    print(f"orig vs simplified : max abs diff {np.abs(ref - sim).max():.2e}")
    print(f"orig vs int8       : max abs diff {np.abs(ref - q).max():.4f}, "
          f"mean {np.abs(ref - q).mean():.4f}, "
          f"corr {np.corrcoef(ref.ravel(), q.ravel())[0, 1]:.5f}")
    for p in (fp32_opt, int8):
        print(f"{p.name}: {p.stat().st_size / 1024:.1f} KiB")
    print(f"original: {(args.input.stat().st_size + args.input.with_name(args.input.name + '.data').stat().st_size) / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
