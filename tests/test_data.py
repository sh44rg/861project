import gzip
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import datasets
import mnist_data


class DataTests(unittest.TestCase):
    def test_label_count_and_short_headers_are_checked(self):
        for payload in (struct.pack(">II", 2049, 3) + b"\x01\x02", b"short"):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "labels.gz"
                path.write_bytes(gzip.compress(payload))
                with self.assertRaises(ValueError):
                    mnist_data._labels(path)

    def test_mnist_image_label_counts_must_match(self):
        with patch.object(mnist_data, "_images", return_value=np.zeros((2, 28, 28), dtype=np.uint8)), \
                patch.object(mnist_data, "_labels", return_value=np.zeros(1, dtype=np.uint8)):
            with self.assertRaises(ValueError):
                mnist_data.load_mnist(Path("unused"))

    def test_interrupted_download_does_not_poison_retry(self):
        def interrupt(url, target):
            Path(target).write_bytes(b"incomplete")
            raise OSError("connection interrupted")

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(datasets.urllib.request, "urlretrieve", side_effect=interrupt):
            with self.assertRaises(OSError):
                datasets.download_mnist(Path(tmp))
            self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == "__main__":
    unittest.main()

