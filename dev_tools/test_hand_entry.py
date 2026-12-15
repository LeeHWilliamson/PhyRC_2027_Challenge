import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from hand_entry import vertical_states,persistent_vertical,longitudinal_sample,passage_summary


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.hands=np.array([[-.2,0.,0.],[.2,0.,0.]])
        self.axes=np.array([[0.,1.,0.],[0.,1.,0.]])
    def hem(self,y):
        return np.array([[h[0]+x,y,z] for h in self.hands
                         for x in (-.02,0.,.02) for z in (-.03,-.02,.02,.03)])
    def sample(self,y,fitted=(True,True)):
        return longitudinal_sample(self.hem(y),self.hands,self.axes,[.04,.04],fitted)
    def test_vertical(self):
        m={"sides":[dict(samples=12,lower_m=.02,upper_m=.08),
                    dict(samples=12,lower_m=-.02,upper_m=.03)]}
        row=vertical_states(m,self.hands)
        self.assertEqual(row,["above","straddles"])
        self.assertEqual(persistent_vertical([row]*3),["above",None])
        self.assertEqual(persistent_vertical([row,row,["unknown","straddles"]]),[None,None])
        self.assertEqual(vertical_states(None,self.hands),["unknown","unknown"])
    def test_passage(self):
        baseline=self.sample(-.10)
        history=[dict(hands=self.sample(.10)) for _ in range(3)]
        self.assertTrue(all(x["state"]=="probable_passage" for x in passage_summary(baseline,history)))
    def test_nonpassage(self):
        baseline=self.sample(-.10)
        history=[dict(hands=self.sample(-.08)) for _ in range(3)]
        self.assertTrue(all(x["state"]=="probable_nonpassage" for x in passage_summary(baseline,history)))
    def test_missing_or_unfitted_is_uncertain(self):
        baseline=self.sample(-.10,(False,True))
        unknown=longitudinal_sample(np.empty((0,3)),self.hands,self.axes,[.04,.04],[False,True])
        history=[dict(hands=self.sample(-.08,(False,True))) for _ in range(2)]+[dict(hands=unknown)]
        self.assertTrue(all(x["state"]=="uncertain" for x in passage_summary(baseline,history)))

if __name__=="__main__":
    unittest.main()
