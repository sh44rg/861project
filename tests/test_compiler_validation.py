import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import compile as compiler
import nets


def parameters(spec):
    result = []
    for layer, info in zip(spec["layers"], nets.geometry(spec)):
        shape = ((layer["out"], info["in"][0], layer["k"], layer["k"])
                 if layer["type"] == "conv" else (layer["out"], int(np.prod(info["in"]))))
        result.append({"weight": np.zeros(shape, dtype=np.int8),
                       "bias": np.zeros(layer["out"], dtype=np.int32),
                       "multiplier": np.ones(layer["out"], dtype=np.int32),
                       "shift": np.ones(layer["out"], dtype=np.int32)})
    return result


class CompilerValidationTests(unittest.TestCase):
    def setUp(self):
        self.spec = {"input": (1, 4, 4), "layers": [nets.fc(2)]}
        self.layers = parameters(self.spec)

    def test_rejects_invalid_array_parameters(self):
        for config in (dict(lanes=0), dict(par=0), dict(lanes=-1), dict(pool_lanes=0), dict(pool_lanes=10)):
            with self.subTest(config=config), self.assertRaises(ValueError):
                compiler.build(self.spec, self.layers, **(dict(lanes=4, par=2) | config))

    def test_missing_layers_cannot_silently_truncate_network(self):
        spec = {"input": (1, 4, 4), "layers": [nets.fc(2), nets.fc(2)]}
        with self.assertRaises(ValueError):
            compiler.build(spec, parameters(spec)[:1], 4, 2)

    def test_rejects_invalid_coefficients_and_overflow(self):
        for key, value in (("shift", -1), ("shift", 64), ("multiplier", -1), ("bias", 2**31)):
            layers = copy.deepcopy(self.layers)
            layers[0][key] = np.full(2, value, dtype=np.int64)
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                compiler.build(self.spec, layers, 4, 2)
        layers = copy.deepcopy(self.layers)
        layers[0]["weight"].fill(127)
        layers[0]["bias"].fill(2**31 - 1)
        with self.assertRaises(ValueError):
            compiler.build(self.spec, layers, 4, 2)

    def test_rejects_geometry_that_hardware_would_truncate(self):
        cases = [
            ({"input": (3, 255, 255), "layers": [nets.fc(1)]}, {}),
            ({"input": (1, 255, 255), "layers": [nets.conv(2, 1, pool=(2, 2)), nets.fc(1)]}, {"fuse": False}),
            ({"input": (1, 1, 1), "layers": [nets.conv(1, 1, stride=256), nets.fc(1)]}, {}),
            ({"input": (1, 4, 4), "layers": [nets.conv(1, 1, pool=(4, 4))]}, {}),
        ]
        for spec, options in cases:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                compiler.build(spec, parameters(spec), 32, 4, **options)


if __name__ == "__main__":
    unittest.main()

