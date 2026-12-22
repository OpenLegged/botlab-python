"""Every ORT session runs on bound buffers (``_ort_binding``).

The outputs ORT allocates itself are matched to their names by binding order, an unsupported
element type is refused by name, and two nodes that share a session (one resource id) each bind
buffers of their own, so their constants never overwrite one another.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

from botlab._runtime._processors import _model, _model_session, _ort_binding

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")


def _graph(*outputs):
    """A float32 model over the input ``x`` [2, 2]: one node per ``(op, declared shape)``."""
    x = onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [2, 2])
    nodes, ports = [], []
    for index, (op, shape) in enumerate(outputs):
        name = f"y{index}"
        nodes.append(onnx.helper.make_node(op, ["x"], [name]))
        ports.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape))
    graph = onnx.helper.make_graph(nodes, "g", [x], ports)
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model.SerializeToString()


X = np.array([[-1.0, 2.0], [-3.0, 4.0]], np.float32)


class BoundOrtOutputsTest(unittest.TestCase):
    def _run(self, *outputs):
        session = _ort_binding.bound_session(
            ort.InferenceSession(_graph(*outputs), providers=["CPUExecutionProvider"])
        )
        bound = session.bind({"x": (2, 2)})
        bound.inputs["x"][...] = X
        bound.run()
        return bound

    def test_static_then_allocated_outputs_of_the_same_shape_keep_their_names(self):
        # Both are [2, 2]: a mix-up would not show as a shape error, only as wrong values.
        bound = self._run(("Neg", [2, 2]), ("Abs", ["b", 2]))
        np.testing.assert_array_equal(bound.outputs["y0"], -X)
        np.testing.assert_array_equal(bound.outputs["y1"], abs(X))
        bound = self._run(("Abs", ["b", 2]), ("Neg", [2, 2]))
        np.testing.assert_array_equal(bound.outputs["y0"], abs(X))
        np.testing.assert_array_equal(bound.outputs["y1"], -X)

    def test_every_binding_owns_its_buffers(self):
        session = _ort_binding.bound_session(
            ort.InferenceSession(_graph(("Neg", [2, 2])), providers=["CPUExecutionProvider"])
        )
        first, second = session.bind({"x": (2, 2)}), session.bind({"x": (2, 2)})
        self.assertIsNot(first.inputs["x"], second.inputs["x"])
        self.assertIsNot(first.outputs["y0"], second.outputs["y0"])
        second.inputs["x"][...] = X * 10
        second.run()
        np.testing.assert_array_equal(first.inputs["x"], np.zeros((2, 2), np.float32))

    def test_bfloat16_is_refused_by_name(self):
        class Port:
            name, type = "y", "tensor(bfloat16)"

        with self.assertRaises(ValueError) as ctx:
            _ort_binding._dtype(Port())
        self.assertIn("bfloat16", str(ctx.exception))


class SharedSessionConstantsTest(unittest.TestCase):
    def _scaled(self, tmp_path):
        """``y = x * scale`` with ``x`` [1, 3] and a constant ``scale`` [1]."""
        x = onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 3])
        scale = onnx.helper.make_tensor_value_info("scale", onnx.TensorProto.FLOAT, [1])
        y = onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 3])
        graph = onnx.helper.make_graph(
            [onnx.helper.make_node("Mul", ["x", "scale"], ["y"])], "g", [x, scale], [y]
        )
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
        model.ir_version = 8
        path = tmp_path / "scaled.onnx"
        path.write_bytes(model.SerializeToString())
        return str(path)

    def test_two_nodes_with_different_constants_alternate_on_one_session(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        path = self._scaled(Path(holder.name))
        pool = _model_session.OnnxSessionPool()
        nodes = []
        for factor in (2.0, 5.0):
            processor = _model.ModelProcessor(session_pool=pool)
            processor.init(
                {"nodeId": f"node-{factor}", "resourceId": "scaled", "modelPath": path,
                 "constants": [{"name": "scale", "values": [factor]}]},
                [3],
            )
            nodes.append(processor)
        # One session for the resource, two bindings with their own constant buffers.
        self.assertIs(nodes[0]._runtime.session, nodes[1]._runtime.session)
        obs = np.array([[1.0, 2.0, 3.0]], np.float32)
        nodes[0].compute([obs])
        nodes[1].compute([obs])
        self.assertIsNot(nodes[0]._binding.bound, nodes[1]._binding.bound)
        self.assertIsNot(nodes[0]._binding.bound.inputs["scale"], nodes[1]._binding.bound.inputs["scale"])
        for _ in range(4):
            for processor, factor in zip(nodes, (2.0, 5.0)):
                processor.compute([obs])
                np.testing.assert_array_equal(processor.output_buffers[0], (obs * factor).ravel())


if __name__ == "__main__":
    unittest.main()
