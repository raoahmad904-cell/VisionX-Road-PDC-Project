"""Extract the pretrained MobileNetV2 pooled embedding from the ONNX Model Zoo model."""

import argparse
from pathlib import Path

import onnx
from onnx import TensorProto, helper, shape_inference


def export(source, destination):
    if source.resolve() == destination.resolve():
        raise ValueError("Use a separate path for the pooled encoder.")
    model = shape_inference.infer_shapes(onnx.load(source))
    if len(model.graph.input) != 1:
        raise ValueError("Expected a MobileNetV2 model with one image input.")
    input_proto = model.graph.input[0]
    dims = input_proto.type.tensor_type.shape.dim
    if (
        input_proto.type.tensor_type.elem_type != TensorProto.FLOAT
        or len(dims) != 4
        or [dim.dim_value for dim in dims[1:]] != [3, 224, 224]
    ):
        raise ValueError("Expected float32 RGB input with shape [N,3,224,224].")

    values = {value.name: value for value in model.graph.value_info}
    pools = [
        node.output[0]
        for node in model.graph.node
        if node.op_type == "GlobalAveragePool"
        and node.output[0] in values
        and [dim.dim_value for dim in values[node.output[0]].type.tensor_type.shape.dim[1:]]
        == [1280, 1, 1]
    ]
    if len(pools) != 1:
        raise ValueError("Expected one 1280-channel global average pool.")
    input_name = input_proto.name
    pooled_name = pools[0]
    nodes = list(model.graph.node)
    needed = {pooled_name}
    kept = []
    for node in reversed(nodes):
        if needed.intersection(node.output):
            kept.append(node)
            needed.update(name for name in node.input if name)

    graph = helper.make_graph(
        list(reversed(kept)),
        "VisionX MobileNetV2 pooled encoder",
        [helper.make_tensor_value_info(input_name, TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info(pooled_name, TensorProto.FLOAT, [1, 1280, 1, 1])],
        initializer=[weight for weight in model.graph.initializer if weight.name in needed],
    )
    encoder = helper.make_model(graph, opset_imports=list(model.opset_import), ir_version=model.ir_version)
    onnx.checker.check_model(encoder)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(encoder, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classifier", type=Path)
    parser.add_argument("encoder", type=Path)
    args = parser.parse_args()
    export(args.classifier, args.encoder)
