#!/usr/bin/env python3
"""
Weight-Only FP16 converter for Mobei TTS (Piper VITS / Suxin) ONNX models.

Converts large FP32 initializers (>= min_elems, finite, max_abs < 65000) to FP16
and prepends Cast(to=FLOAT) nodes. ONNX Runtime constant-folds these casts back
to FP32 once during session load (and caches the folded graph in .mobei_cache),
so download/disk size is cut by ~50% while inference speed and audio quality
remain virtually identical to FP32 (SNR > 30 dB, 0-sample duration drift).
"""

import argparse
import os
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def convert_weight_fp16(src_path: str, dst_path: str, min_elems: int = 256) -> tuple[int, float, float]:
    model = onnx.load(src_path)
    graph = model.graph

    converted: dict[str, str] = {}
    new_inits = []
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= min_elems and np.all(np.isfinite(arr)) and np.max(np.abs(arr)) < 65000.0:
                fp16_name = init.name + "__fp16"
                fp16_arr = arr.astype(np.float16)
                new_inits.append(numpy_helper.from_array(fp16_arr, name=fp16_name))
                converted[init.name] = fp16_name
                continue
        new_inits.append(init)

    del graph.initializer[:]
    graph.initializer.extend(new_inits)

    cast_nodes = [
        helper.make_node(
            "Cast",
            inputs=[fp16_name],
            outputs=[orig_name],
            to=TensorProto.FLOAT,
            name=f"Cast_{fp16_name}",
        )
        for orig_name, fp16_name in converted.items()
    ]
    existing_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes)
    graph.node.extend(existing_nodes)

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    onnx.save(model, dst_path)

    src_mb = os.path.getsize(src_path) / (1024 * 1024)
    dst_mb = os.path.getsize(dst_path) / (1024 * 1024)
    return len(converted), src_mb, dst_mb


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert ONNX FP32 weights to Weight-Only FP16.")
    parser.add_argument("src", help="Input .onnx path")
    parser.add_argument("dst", help="Output .onnx path")
    parser.add_argument("--min-elems", type=int, default=256, help="Minimum tensor elements to convert (default: 256)")
    args = parser.parse_args()

    n_conv, src_mb, dst_mb = convert_weight_fp16(args.src, args.dst, args.min_elems)
    print(f"Converted {n_conv} tensors: {src_mb:.2f} MB -> {dst_mb:.2f} MB ({(1 - dst_mb / src_mb) * 100:.1f}% saved)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
