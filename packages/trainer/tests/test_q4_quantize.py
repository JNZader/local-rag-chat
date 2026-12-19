"""Real 4-bit quantization against the locked onnxruntime MatMulNBitsQuantizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from local_rag_ft.export_onnx import OptimumBackend, Q4_EXTERNAL_DATA_NAME, save_q4_with_external_data


def tiny_matmul_model(path: Path) -> Path:
    weight = numpy_helper.from_array(np.random.randn(32, 32).astype(np.float32), name="weight")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["input", "weight"], ["output"])],
        "tiny-matmul",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 32])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 32])],
        [weight],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save_model(model, str(path))
    return path


def external_locations(model_path: Path) -> set[str]:
    loaded = onnx.load(str(model_path), load_external_data=False)
    return {
        entry.value
        for tensor in loaded.graph.initializer
        for entry in tensor.external_data
        if entry.key == "location"
    }


def test_matmul_nbits_quantizer_writes_underscore_external_data(tmp_path: Path) -> None:
    source = tiny_matmul_model(tmp_path / "model.onnx")
    dest = tmp_path / "model_q4.onnx"
    OptimumBackend().quantize_q4(source, dest, block_size=32)

    sidecar = tmp_path / Q4_EXTERNAL_DATA_NAME
    assert dest.exists()
    assert sidecar.exists()
    assert not (tmp_path / "model_q4.onnx.data").exists()
    assert external_locations(dest) == {Q4_EXTERNAL_DATA_NAME}

    quantized = onnx.load(str(dest), load_external_data=False)
    ops = {node.op_type for node in quantized.graph.node}
    assert "MatMulNBits" in ops


def test_save_q4_rewrites_a_dot_data_sidecar(tmp_path: Path) -> None:
    source = tiny_matmul_model(tmp_path / "fp32.onnx")
    dest = tmp_path / "model_q4.onnx"
    save_q4_with_external_data(onnx.load(str(source)), dest)
    assert (tmp_path / "model_q4.onnx_data").exists()
    assert external_locations(dest) == {"model_q4.onnx_data"}
