"""ONNX graph helpers used by the Chotu-TTS export pipeline.

These are model-independent utilities ported from the v0.3.4 export tooling:
initializer deduplication, FP16 table packing, ORT basic optimization, and
identification of FFT/DSP MatMul nodes that must stay FP32 during dynamic
INT8 quantization.
"""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def dedup_inits(model: onnx.ModelProto) -> int:
    """Drop byte-identical initializers and remap every consumer. Returns the count removed."""
    graph = model.graph
    seen: dict[bytes, str] = {}
    remap: dict[str, str] = {}
    unique_inits = []
    dedup_count = 0
    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        h = hashlib.sha256()
        h.update(str(init.data_type).encode())
        h.update(str(tuple(init.dims)).encode())
        h.update(arr.tobytes())
        key = h.digest()
        if key in seen:
            remap[init.name] = seen[key]
            dedup_count += 1
        else:
            seen[key] = init.name
            unique_inits.append(init)
    if remap:
        del graph.initializer[:]
        graph.initializer.extend(unique_inits)
        for node in graph.node:
            for i, inp in enumerate(node.input):
                if inp in remap:
                    node.input[i] = remap[inp]
        for out in graph.output:
            if out.name in remap:
                out.name = remap[out.name]
    return dedup_count


def pack_large_fp32_inits_fp16(model: onnx.ModelProto, min_bytes: int = 16384) -> int:
    """Store FP32 initializers >= ``min_bytes`` as FP16 + a Cast back to FP32."""
    graph = model.graph
    packed = 0
    cast_nodes = []
    remap: dict[str, str] = {}
    new_inits = []
    for init in graph.initializer:
        if init.data_type == onnx.TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.nbytes >= min_bytes:
                f16_name = init.name + "_f16"
                new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=f16_name))
                cast_out = init.name + "_f32"
                cast_nodes.append(
                    onnx.helper.make_node(
                        "Cast",
                        inputs=[f16_name],
                        outputs=[cast_out],
                        to=onnx.TensorProto.FLOAT,
                        name=f"cast_f16_{packed}",
                    )
                )
                remap[init.name] = cast_out
                packed += 1
                continue
        new_inits.append(init)
    if packed > 0:
        del graph.initializer[:]
        graph.initializer.extend(new_inits)
        for node in graph.node:
            for i, inp in enumerate(node.input):
                if inp in remap:
                    node.input[i] = remap[inp]
        existing = list(graph.node)
        del graph.node[:]
        graph.node.extend(cast_nodes)
        graph.node.extend(existing)
    return packed


def dedup_and_optimize_onnx(
    src_path: Path,
    dst_path: Path,
    run_ort_basic: bool = True,
    pack_fp16_tables: bool = False,
) -> dict:
    """Optionally run ORT basic optimizations, dedup initializers, and strip metadata."""
    import onnxruntime as ort

    work_path = src_path
    tmp_opt = None
    if run_ort_basic:
        with tempfile.NamedTemporaryFile(
            suffix="_opt.onnx", dir=str(dst_path.parent), delete=False
        ) as fh:
            tmp_opt = Path(fh.name)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = str(tmp_opt)
        _ = ort.InferenceSession(str(src_path), sess_options=so, providers=["CPUExecutionProvider"])
        work_path = tmp_opt

    model = onnx.load(str(work_path))
    graph = model.graph

    dedup_count = dedup_inits(model)
    fp16_packed = pack_large_fp32_inits_fp16(model) if pack_fp16_tables else 0

    used_domains = {n.domain or "" for n in graph.node}
    kept_opsets = [op for op in model.opset_import if (op.domain or "") in used_domains]
    if not any((op.domain or "") == "" for op in kept_opsets):
        kept_opsets.insert(0, onnx.helper.make_opsetid("", 17))
    del model.opset_import[:]
    model.opset_import.extend(kept_opsets)

    model.doc_string = ""
    graph.doc_string = ""
    del graph.value_info[:]
    for node in graph.node:
        node.doc_string = ""
    for init in graph.initializer:
        init.doc_string = ""

    onnx.checker.check_model(model)
    onnx.save(model, str(dst_path))
    if tmp_opt is not None and tmp_opt.exists():
        tmp_opt.unlink()

    return {
        "nodes": len(graph.node),
        "initializers": len(graph.initializer),
        "deduped": dedup_count,
        "fp16_packed": fp16_packed,
        "size_mb": round(dst_path.stat().st_size / 1e6, 3),
    }


def find_fft_and_dsp_matmul_nodes(onnx_path: Path, n_bins: int = 257) -> list[str]:
    """Return MatMul node names that must stay FP32 (FFT/DSP projections)."""
    model = onnx.load(str(onnx_path))
    init_shapes: dict[str, tuple[int, ...]] = {
        init.name: tuple(int(d) for d in init.dims) for init in model.graph.initializer
    }
    dsp_shapes = {(16, 16), (32, 32), (48, 2 * n_bins), (5, n_bins)}
    dsp_name_hints = ("f16_", "f32_", "phi_fused", "bap_mat")

    exclude: list[str] = []
    for idx, node in enumerate(model.graph.node):
        if node.op_type != "MatMul":
            continue
        is_dsp = False
        for inp in node.input:
            if any(h in inp for h in dsp_name_hints):
                is_dsp = True
                break
            if inp in init_shapes and init_shapes[inp] in dsp_shapes:
                is_dsp = True
                break
        if is_dsp:
            if not node.name:
                node.name = f"dsp_matmul_{idx}"
            exclude.append(node.name)
    return sorted(set(exclude))
