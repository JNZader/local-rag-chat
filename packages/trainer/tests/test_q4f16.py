import onnx
import pytest
from onnx import TensorProto, helper

from local_rag_ft.q4f16 import (
    ContractError,
    assert_transformersjs_contract,
    cache_input_names,
    cache_output_names,
    rewrite_cache_io_to_fp16,
)


def toy(conv: bool = True, attention: bool = False) -> onnx.ModelProto:
    inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 2]),
        helper.make_tensor_value_info("attention_mask", TensorProto.INT64, [1, 2]),
        helper.make_tensor_value_info("logits_in", TensorProto.FLOAT, [1, 4]),
    ]
    outputs = [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 4])]
    nodes = [helper.make_node("Identity", ["logits_in"], ["logits"])]
    if conv:
        inputs.append(helper.make_tensor_value_info("past_conv.0", TensorProto.FLOAT, [1, 4, 3]))
        outputs.append(helper.make_tensor_value_info("present_conv.0", TensorProto.FLOAT, [1, 4, 3]))
        nodes.append(helper.make_node("Identity", ["past_conv.0"], ["present_conv.0"]))
    if attention:
        for kind in ("key", "value"):
            inputs.append(helper.make_tensor_value_info(f"past_key_values.1.{kind}", TensorProto.FLOAT, [1, 2, 3, 4]))
            outputs.append(helper.make_tensor_value_info(f"present.1.{kind}", TensorProto.FLOAT, [1, 2, 3, 4]))
            nodes.append(helper.make_node("Identity", [f"past_key_values.1.{kind}"], [f"present.1.{kind}"]))
    graph = helper.make_graph(nodes, "toy", inputs, outputs)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def test_cache_names_follow_layer_types():
    assert cache_input_names(["conv", "full_attention"]) == ["past_conv.0", "past_key_values.1.key", "past_key_values.1.value"]
    assert cache_output_names(["conv", "full_attention"]) == ["present_conv.0", "present.1.key", "present.1.value"]
    assert cache_input_names(["sliding_attention", "full_attention"]) == [
        "past_key_values.0.key",
        "past_key_values.0.value",
        "past_key_values.1.key",
        "past_key_values.1.value",
    ]
    with pytest.raises(ContractError, match="unsupported"):
        cache_input_names(["mamba"])


def test_cache_io_becomes_fp16_and_logits_stay_fp32():
    model = toy()
    assert rewrite_cache_io_to_fp16(model) == 2
    onnx.checker.check_model(model)
    assert_transformersjs_contract(model, ["conv"], cache_dtype=TensorProto.FLOAT16)
    outputs = {value.name: value for value in model.graph.output}
    assert outputs["logits"].type.tensor_type.elem_type == TensorProto.FLOAT


def test_attention_only_models_get_the_same_treatment():
    model = toy(conv=False, attention=True)
    assert rewrite_cache_io_to_fp16(model) == 4
    onnx.checker.check_model(model)
    names = {value.name: value.type.tensor_type.elem_type for value in model.graph.input}
    assert names["past_key_values.1.key"] == TensorProto.FLOAT16
    assert names["past_key_values.1.value"] == TensorProto.FLOAT16


def test_contract_rejects_a_graph_without_the_expected_cache():
    with pytest.raises(ContractError, match="past_key_values"):
        assert_transformersjs_contract(toy(), ["conv", "full_attention"], cache_dtype=TensorProto.FLOAT)


def test_contract_rejects_missing_io_and_wrong_dtypes():
    model = toy()
    with pytest.raises(ContractError, match="unexpected dtype"):
        assert_transformersjs_contract(model, ["conv"], cache_dtype=TensorProto.FLOAT16)
    del model.graph.input[0]
    with pytest.raises(ContractError, match="input_ids"):
        assert_transformersjs_contract(model, ["conv"], cache_dtype=TensorProto.FLOAT)
    fp16_logits = toy()
    fp16_logits.graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT16
    with pytest.raises(ContractError, match="logits"):
        assert_transformersjs_contract(fp16_logits, ["conv"], cache_dtype=TensorProto.FLOAT)
