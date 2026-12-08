from datetime import datetime,timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"16-forward"))
import verify_shadow as v


class SharedGaugeTest(unittest.TestCase):
    def setUp(self):
        self.t=datetime.fromisoformat("2026-12-08T05:25:00+02:00")
        self.rows=[dict(orig_winter_date=self.t.isoformat(),sid="299",Rain_1_min=.1)]
        self.raw=json.dumps(dict(data=dict(records=self.rows))).encode()
        self.stamp=self.t+timedelta(minutes=5)
        self.receipt=dict(ok=True,http="200",sha256=sha256(self.raw).hexdigest(),
                          request=self.t.isoformat(),receipt=self.stamp.isoformat())

    def issue(self,path,h):
        issue=self.t-timedelta(minutes=h)
        path.write_text(json.dumps(dict(status="recorded before issue",issue=issue.isoformat(),
            recorded_at=(issue-v.MIN).isoformat(),predictions={str(h):dict(target=self.t.isoformat(),growth=.3,live=.2)})))

    def test_shared_pending_and_persisted(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            a,b=root/"a.json",root/"b.json"
            self.issue(a,30);self.issue(b,60)
            def fetch(url,path):
                path.write_bytes(self.raw)
                return self.receipt
            def no_fetch(*args):
                self.fail("Local evidence should satisfy the request")
            v.verify_issue(a,root/"a-result",self.stamp,fetch,{},root/"cache/verification")
            evidence=v.known_evidence(root)
            v.verify_issue(b,root/"b-result",self.t,lambda *args:dict(ok=False),evidence)
            self.assertFalse((root/"b-result").exists())
            v.verify_issue(b,root/"b-result",self.stamp,no_fetch,evidence)
            self.assertEqual(json.loads((root/"b-result").read_text())["labels"]["60"]["brier"]["growth"],(.3-1)**2)
            r=json.loads((root/"b-result").read_text())
            r["labels"]["60"]["mm"]=0
            (root/"b-result").write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError,"Conflicting existing"):
                v.verify_issue(b,root/"b-result",self.stamp,no_fetch,evidence)

    def test_hash_conflict_and_timestamp(self):
        index={}
        v.read_evidence(self.raw,self.receipt,index)
        with self.assertRaisesRegex(ValueError,"differs"):
            v.read_evidence(self.raw+b" ",self.receipt,index)
        raw=self.raw.replace(b'0.1',b'0.2')
        with self.assertRaisesRegex(ValueError,"Conflicting gauge"):
            v.read_evidence(raw,dict(self.receipt,sha256=sha256(raw).hexdigest()),index)
        with self.assertRaisesRegex(ValueError,"publication time"):
            early=(self.t-v.MIN).isoformat()
            v.read_evidence(self.raw,dict(self.receipt,request=early,receipt=early),{})

    def test_old_summary_alone_is_not_a_source(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);saved=root/"shadow-verification";saved.mkdir()
            (saved/"old.json").write_text(json.dumps(dict(labels={"5":dict(target=self.t.isoformat(),mm=1)})))
            self.assertEqual(v.known_evidence(root),{})


if __name__=="__main__":unittest.main()
