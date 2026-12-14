import tempfile
import unittest
from pathlib import Path
import json

from annotate import review, Session


class BlindReview(unittest.TestCase):
    def setUp(self):
        self.clip = dict(times=[0.,.02,.04,.06,.08],video_sha256='id',independent=True)
        self.draft = dict(done=True,marks=[
            dict(frame=0,kind='dead'),dict(frame=1,kind='unknown'),
            dict(frame=2,kind='live'),dict(frame=3,kind='hit',uncertain=True)])

    def test_no_inferred_boundaries(self):
        self.draft['marks'][2]['automatic']=True
        with self.assertRaises(ValueError):
            review('clip',self.draft,self.clip)

    def test_export_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Session(Path(tmp),{'clip':self.clip})
            state = dict(session.state,clips=dict(clip=self.draft))
            session.save(state,export=True)
            labels = json.loads((Path(tmp)/'marks.jsonl').read_text())
            self.assertEqual(labels['unknown_s'],[[.02,.04]])
            self.assertEqual(labels['live_s'],[[.04,.1]])
            self.assertEqual(labels['downtime_s'],[[0.,.02]])
            self.assertEqual(labels['approx_s'],[.06])
