"""Unit tests without original models or data."""
import unittest
import numpy as np
import pandas as pd
from product_controls import ThresholdIndex, quality_check, batch_predict, label_category

NUM=["credit_score"]
CAT=["channel"]
AUDIT={"numeric_train":[{"feature":"credit_score","min":578,"max":850,"quantiles":[642,670,725,764,790,810,830]}],
       "train_fico":[{"band":"<580","n":1},{"band":"580–619","n":1124},{"band":"620–659","n":66386},{"band":"700–739","n":544817}],
       "train_n":2688363}
def frame(fico=720,channel="C"):
    return pd.DataFrame([{"credit_score":fico,"channel":channel}])

class TestThreshold(unittest.TestCase):
    def test_ties_and_endpoints(self):
        y=np.array([0,1,0,1,1]);s=np.array([0,.2,.2,.9,1])
        index=ThresholdIndex(y,s)
        for t in [0,.2,.200001,.5,.9,1]:
            got=index.evaluate(t);pred=s>=t
            self.assertEqual(got["tp"],int(((y==1)&pred).sum()))
            self.assertEqual(got["fp"],int(((y==0)&pred).sum()))
            self.assertEqual(got["fn"],int(((y==1)&~pred).sum()))
            self.assertEqual(got["tn"],int(((y==0)&~pred).sum()))
            self.assertEqual(sum(got[k] for k in ["tp","fp","fn","tn"]),len(y))
    def test_undefined_precision(self):
        self.assertIsNone(ThresholdIndex([0,1],[.1,.2]).evaluate(.9)["precision"])
    def test_invalid(self):
        with self.assertRaises(ValueError):
            ThresholdIndex([0,2],[.1,.2])
        with self.assertRaises(ValueError):
            ThresholdIndex([0,1],[.1,.2]).evaluate(-.1)

class TestQuality(unittest.TestCase):
    def test_complete(self):
        self.assertTrue(quality_check(frame(),AUDIT,NUM,CAT)["allowed"])
    def test_missing(self):
        for value in ["",None,"UNKNOWN","N/A"]:
            self.assertFalse(quality_check(frame(channel=value),AUDIT,NUM,CAT)["allowed"])
    def test_outside_and_rare(self):
        for fico in [550,578,600]:
            self.assertFalse(quality_check(frame(fico),AUDIT,NUM,CAT)["allowed"])
    def test_no_audit(self):
        self.assertFalse(quality_check(frame(),None,NUM,CAT)["allowed"])
    def test_batch_separation(self):
        def validate(row):
            if row["credit_score"]=="bad":
                raise ValueError("bad")
            return frame(row["credit_score"],row["channel"])
        system={"validate":validate,"predict":lambda row:({"lr":.1,"xgb":.2},0)}
        data=pd.DataFrame([{"credit_score":720,"channel":"C"},{"credit_score":550,"channel":"C"},{"credit_score":"bad","channel":"C"}])
        self.assertEqual(batch_predict(data,system,AUDIT,NUM,CAT).status.tolist(),["PREDICT","BLOCKED","INVALID"])
        self.assertEqual(batch_predict(data,system,AUDIT,NUM,CAT,True).status.tolist(),["EXPERIMENT","EXPERIMENT","INVALID"])

if __name__=="__main__":
    unittest.main()
