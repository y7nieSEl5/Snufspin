import unittest

from feedback_loop import decision


class Feedback(unittest.TestCase):
    def test_failure_preserves_detection(self):
        for xy,motion in [(None,[1,1]),([2,2],None)]:
            self.assertEqual(decision([100,100],[],[],xy,motion,.01,True),('skip',[100,100]))

    def test_drop_requires_agreement_and_two_arcs(self):
        for arc,motion,expected in [(False,[1,1],'skip'),(True,[15,15],'skip'),(True,[1,1],'drop')]:
            self.assertEqual(decision([100,100],[],[],[2,2],motion,.05,arc)[0],expected)

    def test_weak_recovery_requires_neighbor_support(self):
        for motion,expected in [([1,1],'weak'),([22,22],'skip')]:
            self.assertEqual(decision(None,[],[[2,2,.2]],[2,3],motion,0,True)[0],expected)
