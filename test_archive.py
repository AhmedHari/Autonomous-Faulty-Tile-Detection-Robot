import ast
import csv
import hashlib
import importlib.util
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

class ArchiveTests(unittest.TestCase):
    def test_source_integrity(self):
        with (ROOT / 'source-manifest.csv').open() as fp:
            rows = list(csv.DictReader(fp))
        self.assertEqual(len(rows), 29)
        for row in rows:
            with self.subTest(path=row['path']):
                h = hashlib.sha256((ROOT / row['path']).read_bytes()).hexdigest()
                self.assertEqual(h, row['extracted_sha256'])
                if row['verification'] == 'SHA256 matched':
                    self.assertEqual(h, row['report_sha256'])
        self.assertEqual(sum(row['verification'] == 'SHA256 matched' for row in rows), 27)

    def test_python_syntax(self):
        files = list((ROOT / 'acoustic').rglob('*.py'))
        self.assertEqual(len(files), 18)
        for f in files:
            with self.subTest(path=f):
                ast.parse(f.read_text(encoding='utf-8-sig'))

    def test_serial_frame_and_crc(self):
        path = ROOT / 'acoustic/Analysis/Hammer Recorder/protocol.py'
        spec = importlib.util.spec_from_file_location('original_protocol', path)
        protocol = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(protocol)
        frame = protocol.encode('I', b'test')
        parser = protocol.Parser()
        self.assertEqual(parser.feed(frame[:3]), [])
        self.assertEqual(parser.feed(frame[3:]), [('I', b'test')])
        bad = bytearray(frame)
        bad[-1] ^= 1
        self.assertEqual(parser.feed(bad), [])
        self.assertGreaterEqual(parser.bad_crc, 1)

    def test_sample_encoding(self):
        path = ROOT / 'acoustic/Analysis/Hammer Recorder/protocol.py'
        spec = importlib.util.spec_from_file_location('original_protocol', path)
        protocol = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(protocol)
        for values in ([0, 1023, 1, 512, 777], [502, 506, 508, 501, 500]):
            for adaptive in (False, True):
                with self.subTest(values=values, adaptive=adaptive):
                    encoded = protocol.encode_samples(values, 10, adaptive=adaptive)
                    decoded = protocol.decode_samples(encoded, len(values), {'stored_bits':10,'protocol':4 if adaptive else 3})
                    np.testing.assert_array_equal(decoded, values)

if __name__ == '__main__':
    unittest.main()
