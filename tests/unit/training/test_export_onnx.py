from __future__ import annotations

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import numpy_helper  # noqa: E402

from training.onnx_graph import dedup_inits, find_fft_and_dsp_matmul_nodes  # noqa: E402
from training.onnx_quant import minify_names, pack_inits_int8_and_fp16  # noqa: E402


def _make_model(initializers, nodes, inputs, outputs):
    graph = onnx.helper.make_graph(nodes, "g", inputs, outputs, initializer=initializers)
    return onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])


def _tensor(name: str, arr: np.ndarray):
    return numpy_helper.from_array(arr, name=name)


def test_dedup_inits_remaps_consumers():
    a = _tensor("a", np.arange(6, dtype=np.float32).reshape(2, 3))
    b = _tensor("b", np.arange(6, dtype=np.float32).reshape(2, 3))
    node = onnx.helper.make_node("Add", ["a", "b"], ["y"], name="add")
    model = _make_model(
        [a, b],
        [node],
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [2, 3])],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2, 3])],
    )

    assert dedup_inits(model) == 1
    assert [i.name for i in model.graph.initializer] == ["a"]
    assert list(model.graph.node[0].input) == ["a", "a"]


def test_pack_inits_int8_and_fp16():
    small = _tensor("small", np.linspace(-1.0, 1.0, 12, dtype=np.float32).reshape(3, 4))
    big = _tensor("big", np.linspace(-1.0, 1.0, 64, dtype=np.float32))
    n1 = onnx.helper.make_node("Identity", ["small"], ["y1"], name="id1")
    n2 = onnx.helper.make_node("Identity", ["big"], ["y2"], name="id2")
    model = _make_model(
        [small, big],
        [n1, n2],
        [],
        [
            onnx.helper.make_tensor_value_info("y1", onnx.TensorProto.FLOAT, [3, 4]),
            onnx.helper.make_tensor_value_info("y2", onnx.TensorProto.FLOAT, [64]),
        ],
    )

    n_int8, n_fp16 = pack_inits_int8_and_fp16(
        model, {"small"}, set(), fp16_min_bytes=64
    )

    assert (n_int8, n_fp16) == (1, 1)
    types = {i.name: i.data_type for i in model.graph.initializer}
    assert types["small_i8"] == onnx.TensorProto.INT8
    assert types["big_f16"] == onnx.TensorProto.FLOAT16
    assert [n.op_type for n in model.graph.node[:3]] == ["Cast", "Mul", "Cast"]


def test_minify_names_preserves_io():
    w = _tensor("weight", np.ones((2, 2), dtype=np.float32))
    node = onnx.helper.make_node("MatMul", ["ids", "weight"], ["hidden"], name="mm")
    model = _make_model(
        [w],
        [node],
        [onnx.helper.make_tensor_value_info("ids", onnx.TensorProto.FLOAT, [1, 2])],
        [onnx.helper.make_tensor_value_info("hidden", onnx.TensorProto.FLOAT, [1, 2])],
    )

    minify_names(model)

    assert model.graph.input[0].name == "ids"
    assert model.graph.output[0].name == "hidden"
    assert model.graph.initializer[0].name.startswith("t")
    assert model.graph.node[0].name == "n0"


def test_find_fft_and_dsp_matmul_nodes(tmp_path):
    f = _tensor("f16_re", np.ones((16, 16), dtype=np.float32))
    w = _tensor("plain", np.ones((8, 8), dtype=np.float32))
    n1 = onnx.helper.make_node("MatMul", ["x", "f16_re"], ["a"], name="fft_mm")
    n2 = onnx.helper.make_node("MatMul", ["a", "plain"], ["y"], name="plain_mm")
    model = _make_model(
        [f, w],
        [n1, n2],
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 16])],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 8])],
    )
    path = tmp_path / "m.onnx"
    onnx.save(model, str(path))

    assert find_fft_and_dsp_matmul_nodes(path, n_bins=257) == ["fft_mm"]
