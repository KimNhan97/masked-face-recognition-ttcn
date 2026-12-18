import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("root_test_rtsp", ROOT / "test_rtsp.py")
root_test_rtsp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(root_test_rtsp)
read_exact_bytes = root_test_rtsp.read_exact_bytes


class FakeStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)

    def read(self, size):
        if not self._chunks:
            return b""
        chunk = self._chunks.pop(0)
        return chunk if isinstance(chunk, (bytes, bytearray)) else b""


class TestRTSPStreamHelpers(unittest.TestCase):
    def test_read_exact_bytes_accumulates_partial_reads(self):
        stream = FakeStream([b"ab", b"c", b"def", b""])
        self.assertEqual(read_exact_bytes(stream, 6), b"abcdef")

    def test_read_exact_bytes_raises_on_truncated_stream(self):
        stream = FakeStream([b"abc"])
        with self.assertRaises(EOFError):
            read_exact_bytes(stream, 5)
