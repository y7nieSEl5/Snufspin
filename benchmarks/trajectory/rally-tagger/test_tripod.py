import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from annotate import blind_batch
from tripod_source import clock_filter


class Tripod(unittest.TestCase):
    def test_sidecar_not_constant_fps(self):
        t = np.array([120,130,141,151,160])/600
        self.assertEqual(clock_filter(t), "settb=1/600,setpts='10*N+1*gte(N,2)-1*gte(N,4)'")
        with self.assertRaises(ValueError):
            clock_filter(np.array([0,.016,.031]))

    def test_blind_inventory(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/'tripod'
            folder.mkdir()
            for key in ['p1','p2','p3']:
                (folder/f'{key}.mp4').write_bytes(key.encode())
                info = dict(id=key,proxy_sha256=hashlib.sha256(key.encode()).hexdigest(),
                            times=[0.,.017],video_sha256=key,points={'1':[.1,.2]})
                (folder/f'{key}.json').write_text(json.dumps(info))
            clips,_ = blind_batch(folder)
            self.assertEqual(set(clips),{'p1','p2','p3'})
            self.assertTrue(all(c['independent'] and 'points' not in c for c in clips.values()))
            (folder/'p1.mp4').write_bytes(b'p2')
            with self.assertRaises(ValueError):
                blind_batch(folder)
