"""Rebuild the WakeNet ONNX as a TFLite-Micro-friendly full-INT8 .tflite.

onnx2tf output is not TFLM-compatible (LayerNormalization, ReduceL2/Div, many
Transposes). Here the network is re-expressed with channels-last tensors and only
CONV_2D / DEPTHWISE_CONV_2D / PAD / LOGISTIC / MUL / ADD / MEAN / RSQRT / SQUARE ...
using the trained weights read from the ONNX initializers.

Layout: input (1, 64, 1, 26) NHWC  ->  output (1, 64, 1, 2).
"""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from onnx import numpy_helper as nh

ROOT = Path(__file__).resolve().parent
W = 64
DILATIONS = [1, 2, 3, 4, 3]
EPS_LN = 1e-5
EPS_L2 = 1e-7


def load_weights(path: Path):
    from quantize import load_fp32
    m = load_fp32(path)
    return {t.name: nh.to_array(t) for t in m.graph.initializer}


def pw(x, I, name):
    w = tf.constant(I[f"{name}.weight"][:, :, 0].T[None, None], tf.float32)  # (1,1,in,out)
    return tf.nn.bias_add(tf.nn.conv2d(x, w, 1, "VALID"), tf.constant(I[f"{name}.bias"]))


def layer_norm(x, I, name):
    g, b = I[f"{name}.weight"], I[f"{name}.bias"]
    mean = tf.reduce_mean(x, axis=-1, keepdims=True)
    xc = x - mean
    var = tf.reduce_mean(xc * xc, axis=-1, keepdims=True)
    return xc * tf.math.rsqrt(var + EPS_LN) * g + b


def forward(x, I, head=True):
    x = pw(x, I, "conv1")
    x = layer_norm(x, I, "ln0")
    res = x
    for i, d in enumerate(DILATIONS):
        p = f"liglus.{i}"
        h = pw(x, I, f"{p}.wg")
        gate, val = h[..., :128], h[..., 128:]
        h = tf.sigmoid(gate) * val
        h = tf.pad(h, [[0, 0], [4 * d, 0], [0, 0], [0, 0]])
        wd = tf.constant(I[f"{p}.wd.weight"][:, 0, :].T[:, None, :, None], tf.float32)  # (5,1,128,1)
        h = tf.nn.depthwise_conv2d(h, wd, [1, 1, 1, 1], "VALID", dilations=[d, 1])
        h = tf.nn.bias_add(h, tf.constant(I[f"{p}.wd.bias"]))
        h = layer_norm(h, I, f"{p}.ln")
        x = pw(h, I, f"{p}.wo")
    x = x + res
    x = pw(x, I, "conv2")
    if not head:  # backbone only: (1,64,1,64) feature, L2-norm + conv3 done in float on the MCU
        return x
    ss = tf.reduce_sum(x * x, axis=-1, keepdims=True)
    x = x * tf.math.rsqrt(tf.maximum(ss, EPS_L2 ** 2))
    return pw(x, I, "conv3")


def build(I, head=True):
    @tf.function(input_signature=[tf.TensorSpec([1, W, 1, 26], tf.float32, name="fbank")])
    def f(x):
        return forward(x, I, head)
    return f


def windows(dataset: Path, stride: int, limit: int):
    d = np.load(dataset, allow_pickle=True)
    out = []
    for f in d["feats"]:
        f = np.asarray(f, np.float32)
        if f.shape[0] < W:
            f = np.pad(f, ((0, W - f.shape[0]), (0, 0)), mode="edge")
        for s in range(0, f.shape[0] - W + 1, stride):
            out.append(f[s:s + W][None, :, None, :])
    rng = np.random.default_rng(0)
    if len(out) > limit:
        out = [out[i] for i in sorted(rng.choice(len(out), limit, replace=False))]
    return out


def convert(model, calib, full_int8: bool):
    c = tf.lite.TFLiteConverter.from_concrete_functions([model.get_concrete_function()], model)
    if full_int8:
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.representative_dataset = lambda: ([w] for w in calib)
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        c.inference_input_type = tf.int8
        c.inference_output_type = tf.int8
    return c.convert()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, default=ROOT / "onnx/wakeup_nihaodongxin.onnx")
    ap.add_argument("--dataset", type=Path, default=ROOT / "data/dataset.npz")
    ap.add_argument("--outdir", type=Path, default=ROOT / "tflite")
    args = ap.parse_args()
    args.outdir.mkdir(exist_ok=True)

    I = load_weights(args.onnx)
    model = build(I)
    calib = windows(args.dataset, 16, 500)

    # parity vs ONNX fp32
    import onnxruntime as ort
    from quantize import load_fp32
    s = ort.InferenceSession(load_fp32(args.onnx).SerializeToString())
    test = windows(args.dataset, 7, 50)
    err = max(np.abs(model(tf.constant(w)).numpy()[0, :, 0, :].T - s.run(None, {"fbank": w[0, :, 0, :].T[None]})[0][0]).max()
              for w in test)
    print(f"keras vs onnx fp32 max abs diff: {err:.2e}")

    (args.outdir / "wakeup_nihaodongxin_tflm_fp32.tflite").write_bytes(convert(model, calib, False))
    try:
        b = convert(model, calib, True)
        (args.outdir / "wakeup_nihaodongxin_tflm_int8.tflite").write_bytes(b)
        print("full int8 ok", len(b))
    except Exception as e:  # noqa: BLE001
        print("full int8 conversion failed:", str(e)[:600])

    # variant B: int8 backbone + float head (higher score fidelity); head = L2-norm + 64->2 linear
    b = convert(build(I, head=False), calib, True)
    (args.outdir / "wakeup_nihaodongxin_tflm_backbone_int8.tflite").write_bytes(b)
    w, bias = I["conv3.weight"][:, :, 0], I["conv3.bias"]
    lines = ["// out[c] = sum_k w[c][k] * (h[k] / max(||h||, 1e-7)) + b[c]",
             "// h = dequantized backbone output (64 ch), per frame",
             "static const float kHeadW[2][64] = {"]
    lines += ["  {" + ", ".join(f"{v:.9g}f" for v in r) + "}," for r in w]
    lines += ["};", "static const float kHeadB[2] = {" + ", ".join(f"{v:.9g}f" for v in bias) + "};"]
    (args.outdir / "wakeup_head.h").write_text("\n".join(lines) + "\n")
    print("backbone int8 ok", len(b))


if __name__ == "__main__":
    main()
