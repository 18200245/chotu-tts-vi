"""ONNX quantization helpers for the Chotu-TTS export pipeline.

``pack_inits_int8_and_fp16`` shrinks a dynamically-quantized model further by
INT8-packing selected static tables (with a Cast+Mul dequant) and FP16-packing
the remaining large FP32 tables. ``minify_names`` shortens internal tensor names
while preserving the public graph inputs and outputs.
"""
from __future__ import annotations

import numpy as np
import onnx
from onnx import numpy_helper

# Depthwise stem conv weight, always worth packing.
_DW_CONV_SHAPE = (120, 1, 7)


def pack_inits_int8_and_fp16(
    model: onnx.ModelProto,
    int8_names: set[str],
    per_row_int8_names: set[str],
    fp16_min_bytes: int = 1024,
) -> tuple[int, int]:
    """Pack selected FP32 initializers to INT8 (+ scale -> Cast+Mul) and the rest >= limit to FP16."""
    graph = model.graph
    n_int8 = 0
    n_fp16 = 0
    prepend_nodes = []
    remap: dict[str, str] = {}
    new_inits = []

    for init in graph.initializer:
        if init.data_type == onnx.TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            is_dw_conv = arr.shape == _DW_CONV_SHAPE
            if init.name in int8_names or init.name in per_row_int8_names or is_dw_conv:
                if (init.name in per_row_int8_names) and arr.ndim >= 2:
                    # Per-axis-0 symmetric int8 quantization (high precision for Conv/Emb/Phi).
                    reduce_axes = tuple(range(1, arr.ndim))
                    max_abs = np.max(np.abs(arr), axis=reduce_axes, keepdims=True)
                    scale = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
                else:
                    max_abs = float(np.max(np.abs(arr)))
                    scale = np.array(max(max_abs / 127.0, 1e-8), dtype=np.float32)
                q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
                q_name = init.name + "_i8"
                s_name = init.name + "_sc"
                c_out = init.name + "_f32c"
                m_out = init.name + "_f32"
                new_inits.append(numpy_helper.from_array(q, name=q_name))
                new_inits.append(numpy_helper.from_array(scale, name=s_name))
                prepend_nodes.append(
                    onnx.helper.make_node(
                        "Cast",
                        inputs=[q_name],
                        outputs=[c_out],
                        to=onnx.TensorProto.FLOAT,
                        name=f"cast_i8_{n_int8}",
                    )
                )
                prepend_nodes.append(
                    onnx.helper.make_node(
                        "Mul", inputs=[c_out, s_name], outputs=[m_out], name=f"mul_i8_{n_int8}"
                    )
                )
                remap[init.name] = m_out
                n_int8 += 1
                continue
            elif arr.nbytes >= fp16_min_bytes:
                f16_name = init.name + "_f16"
                c_out = init.name + "_f32"
                new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=f16_name))
                prepend_nodes.append(
                    onnx.helper.make_node(
                        "Cast",
                        inputs=[f16_name],
                        outputs=[c_out],
                        to=onnx.TensorProto.FLOAT,
                        name=f"cast_f16_{n_fp16}",
                    )
                )
                remap[init.name] = c_out
                n_fp16 += 1
                continue
        new_inits.append(init)

    if remap:
        del graph.initializer[:]
        graph.initializer.extend(new_inits)
        for node in graph.node:
            for i, inp in enumerate(node.input):
                if inp in remap:
                    node.input[i] = remap[inp]
        existing = list(graph.node)
        del graph.node[:]
        graph.node.extend(prepend_nodes)
        graph.node.extend(existing)
    return n_int8, n_fp16


def minify_names(model: onnx.ModelProto) -> None:
    """Rename internal tensors to ``t<N>`` while keeping graph inputs/outputs intact."""
    graph = model.graph
    io_names = {i.name for i in graph.input} | {o.name for o in graph.output}
    name_map: dict[str, str] = {}
    counter = 0

    def short(name: str) -> str:
        nonlocal counter
        if not name or name in io_names:
            return name
        if name not in name_map:
            name_map[name] = f"t{counter}"
            counter += 1
        return name_map[name]

    for init in graph.initializer:
        init.name = short(init.name)
    for idx, node in enumerate(graph.node):
        node.name = f"n{idx}"
        for i, inp in enumerate(node.input):
            node.input[i] = short(inp)
        for i, out in enumerate(node.output):
            node.output[i] = short(out)
