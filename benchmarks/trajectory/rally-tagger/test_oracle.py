import unittest

from oracle import cut, eligible, reason


class OracleTest(unittest.TestCase):
    def test_exclude_multiple_bounces_and_net(self):
        events = [dict(time_s=t, kind='hit') for t in [0, 1, 2, 3]]
        events += [dict(time_s=t, kind='bounce') for t in [.2, 1.3, 1.4, 2.1]]
        events.append(dict(time_s=2.4, kind='net'))
        self.assertEqual(list(eligible(dict(events=events))), [(0, 0, 1, .2)])

    def test_cut_excludes_next_contact(self):
        samples = [dict(time_s=t, pixel=[1,2]) for t in [0., 1., 1.25, 2.]]
        d = cut(dict(samples=samples, camera={}), 1., 2.)
        self.assertEqual([p['time_s'] for p in d['detections']], [0., .25])

    def test_raw_gap_and_confidence(self):
        times = [i*.02 for i in range(6)] + [.3,.32,.34,.36]
        job = dict(input=dict(detections=[dict(time_s=t) for t in times]), proposal_s=.11)
        row = dict(method='unresolved', detected_bounce=None, confidence=[1.]*10)
        self.assertEqual(reason(job,row),'raw_gap')
        job['input']['detections'] = [dict(time_s=i*.02) for i in range(10)]
        row['confidence'][-1] = .2
        self.assertEqual(reason(job,row),'trusted_count')
