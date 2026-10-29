import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import compile as accel_compile  # noqa: E402
import nets  # noqa: E402
import qnet  # noqa: E402
from fixed import round_shift_scalar  # noqa: E402

try:
    import torch  # noqa: F401

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def _slow_layer(x, params, layer):
    """Loop-level conv/fc + requant + ReLU + pool: an independent golden model."""

    weight = params["weight"].astype(np.int64)
    if layer["type"] == "fc":
        acc = weight.reshape(weight.shape[0], -1) @ x.reshape(-1).astype(np.int64) + params["bias"]
        out = np.array([round_shift_scalar(int(a) * int(m), int(s))
                        for a, m, s in zip(acc, params["multiplier"], params["shift"])])
        out = np.clip(out, -128, 127)
        return np.maximum(out, 0) if layer["relu"] else out
    channels, height, width = x.shape
    k, stride, pad = layer["k"], layer["stride"], layer["pad"]
    padded = np.zeros((channels, height + 2 * pad, width + 2 * pad), dtype=np.int64)
    padded[:, pad:pad + height, pad:pad + width] = x
    out_h = nets.conv_out(height, k, stride, pad)
    out_w = nets.conv_out(width, k, stride, pad)
    out = np.zeros((weight.shape[0], out_h, out_w), dtype=np.int64)
    for oc in range(weight.shape[0]):
        for oy in range(out_h):
            for ox in range(out_w):
                window = padded[:, oy * stride:oy * stride + k, ox * stride:ox * stride + k]
                acc = int((window * weight[oc]).sum()) + int(params["bias"][oc])
                value = round_shift_scalar(acc * int(params["multiplier"][oc]), int(params["shift"][oc]))
                out[oc, oy, ox] = max(min(value, 127), -128)
    if layer["relu"]:
        out = np.maximum(out, 0)
    if layer["pool"]:
        pk, ps = layer["pool"]
        ph, pw = nets.pool_out(out_h, pk, ps), nets.pool_out(out_w, pk, ps)
        out = np.array([[[out[c, y * ps:y * ps + pk, x * ps:x * ps + pk].max()
                          for x in range(pw)] for y in range(ph)] for c in range(out.shape[0])])
    return out


@unittest.skipUnless(HAVE_TORCH, "PyTorch is required for the golden model")
class GoldenModelTests(unittest.TestCase):
    def test_float_report_batches_match_full_forward(self):
        import train
        import datasets
        from unittest.mock import patch

        spec = {"dataset": "mnist", "input": (1, 1, 1), "layers": [nets.fc(2, relu=False)]}
        folded = [{"weight": np.array([[1.0], [-1.0]]), "bias": np.array([-0.5, 0.5])}]
        images = np.random.default_rng(1).integers(0, 256, (1001, 1, 1, 1), dtype=np.uint8)
        expected = nets.float_forward(folded, spec, datasets.normalise("mnist", images)).argmax(1).numpy()
        with patch.object(nets, "float_forward", wraps=nets.float_forward) as forward:
            actual = train.predict_folded(folded, spec, images, batch=500)
            self.assertEqual([len(call.args[2]) for call in forward.call_args_list], [500, 500, 1])
        np.testing.assert_array_equal(actual, expected)

    def test_float_builder_respects_conv_without_relu(self):
        import torch

        spec = {"input": (1, 3, 3), "layers": [nets.conv(1, 1, relu=False), nets.fc(1, relu=False)]}
        model = nets.build_torch(spec).eval()
        with torch.no_grad():
            for module in model:
                if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                    module.weight.fill_(1)
                    module.bias.zero_()
            pixels = -torch.ones((2, 1, 3, 3))
            direct = model(pixels).numpy()
        folded = nets.float_forward(nets.fold_batchnorm(model, spec), spec, pixels).numpy()
        np.testing.assert_allclose(direct, folded, atol=1e-5)
        self.assertTrue((direct < 0).all())

    def test_requant_matches_scalar_definition(self):
        import torch

        rng = np.random.default_rng(3)
        acc = rng.integers(-2**31 + 1, 2**31 - 1, size=(1, 4, 50))
        mult = rng.integers(1, 2**31 - 1, size=4)
        shift = rng.integers(20, 50, size=4)
        got = qnet.requant(torch.from_numpy(acc), mult, shift, relu=False).numpy()
        for c in range(4):
            for i in range(50):
                want = max(min(round_shift_scalar(int(acc[0, c, i]) * int(mult[c]), int(shift[c])), 127), -128)
                self.assertEqual(got[0, c, i], want)

    def test_integer_forward_matches_loop_reference(self):
        for seed in range(12):
            spec, layers, x = accel_compile.random_layer(seed)
            outputs = accel_compile.reference_outputs(spec, layers, x)
            current = x
            for index, layer in enumerate(spec["layers"]):
                current = _slow_layer(current, layers[index], layer)
                np.testing.assert_array_equal(outputs[index]["pool"].reshape(current.shape), current,
                                              err_msg=f"seed {seed} layer {index}")

    def test_tap_table_and_weight_rows(self):
        spec, layers, _ = accel_compile.random_layer(5)
        for flatten in (True, False):
            design = accel_compile.build(spec, layers, lanes=7, par=3, flatten=flatten)
            entry = design["layers"][0]
            info = nets.geometry(spec)[0]
            channels, height, width = info["in"]
            k = spec["layers"][0]["k"]
            taps = design["taps"][entry["tap_base"]:entry["tap_base"] + entry["groups"]]
            seen = []
            for group in taps:
                for word in group:
                    if word >> 31:
                        ky, kx = (word >> 20) & 15, (word >> 24) & 15
                        ic = ((word & 0xFFFFF) - ky * width - kx) // (height * width)
                        seen.append((ic, ky, kx))
            self.assertEqual(sorted(seen), [(c, y, x) for c in range(channels) for y in range(k) for x in range(k)])
            rows = design["weights"][:entry["groups"]].reshape(entry["groups"], 3, 7)
            weight = layers[0]["weight"]
            for g, group in enumerate(taps):
                for lane, word in enumerate(group):
                    if word >> 31:
                        ky, kx = (word >> 20) & 15, (word >> 24) & 15
                        ic = ((word & 0xFFFFF) - ky * width - kx) // (height * width)
                        for p in range(min(3, weight.shape[0])):
                            self.assertEqual(rows[g, p, lane], weight[p, ic, ky, kx])

    def test_accumulator_bound_rejects_overflow(self):
        layer = {"weight": np.full((1, 140000), 127, dtype=np.int8), "bias": np.zeros(1, dtype=np.int32),
                 "multiplier": np.ones(1, dtype=np.int32), "shift": np.ones(1, dtype=np.int32)}
        with self.assertRaises(ValueError):
            qnet.check_accumulator_bound([layer])


@unittest.skipUnless(HAVE_TORCH and shutil.which("iverilog"), "needs PyTorch and Icarus Verilog")
class AcceleratorSimulationTests(unittest.TestCase):
    def test_weight_rom_larger_than_twenty_bits(self):
        import sim

        # The second layer's final coefficient lies above address 2**20.
        # Earlier addresses hold zero, so wrapping the ROM address loses it.
        spec = {"input": (1, 1, 1), "layers": [nets.fc(65535), nets.fc(17, relu=False)]}
        layers = []
        for outputs, inputs in ((65535, 1), (17, 65535)):
            layers.append({"weight": np.zeros((outputs, inputs), dtype=np.int8),
                           "bias": np.zeros(outputs, dtype=np.int32),
                           "multiplier": np.ones(outputs, dtype=np.int32),
                           "shift": np.zeros(outputs, dtype=np.int32)})
        layers[0]["bias"].fill(1)
        layers[1]["weight"][-1, -1] = 7
        x = np.ones((1, 1, 1), dtype=np.int8)
        design = accel_compile.build(spec, layers, lanes=1, par=1)
        outputs = accel_compile.reference_outputs(spec, layers, x)
        with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
            directory = Path(tmp)
            summary = accel_compile.write(directory, design, x, outputs, {})
            self.assertEqual(summary["params"]["RW"], 21)
            self.assertIn("RW=21", (directory / "params.tcl").read_text())
            result = sim.run_icarus(directory)
            self.assertTrue(result["passed"], result["log"][-800:])
            self.assertEqual(result["class"], 16)

    def test_random_layers_bit_exact(self):
        import sim

        configs = [dict(lanes=64, par=16), dict(lanes=5, par=3, fuse=False, flatten=False, pool_lanes=2)]
        with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
            for seed, config in zip((101, 102, 103, 104), configs * 2):
                directory = Path(tmp) / f"r{seed}"
                accel_compile.compile_random(seed, directory, **config)
                result = sim.run_icarus(directory)
                self.assertTrue(result["passed"], result["log"][-800:])

    def test_trained_models_bit_exact(self):
        import sim

        with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
            for name in nets.SPECS:
                if not (qnet.model_dir(name) / "quantized.npz").exists():
                    continue
                directory = Path(tmp) / name
                try:
                    accel_compile.compile_image(name, 3, directory)
                except FileNotFoundError:
                    self.skipTest(f"dataset for {name} not downloaded (make data)")
                result = sim.run(directory)
                self.assertTrue(result["passed"], result["log"][-800:])


if __name__ == "__main__":
    unittest.main()
