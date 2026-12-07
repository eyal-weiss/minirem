"""The engine in minirem/ is the engine that produced the records: its files are byte-identical to those in
research/, and the hash of the four engine files is the one stored in the records of results/final.jsonl.gz."""
import gzip
import hashlib
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def test_copies():
    for f in ("gmm.py", "gmmk.cpp"):
        a = open(os.path.join(ROOT, "minirem", f), "rb").read()
        b = open(os.path.join(ROOT, "research", f), "rb").read()
        assert a == b, f
    h = hashlib.sha256()
    for f in ("gmm.py", "run.py", "datasets.py", "gmmk.cpp"):
        h.update(open(os.path.join(ROOT, "research", f), "rb").read())
    codes = set()
    with gzip.open(os.path.join(ROOT, "results", "final.jsonl.gz"), "rt") as fh:
        for line in fh:
            codes.add(json.loads(line)["code"])
    assert codes == {h.hexdigest()[:16]}, (codes, h.hexdigest()[:16])
    print("engine copies identical; all records carry", h.hexdigest()[:16])


if __name__ == "__main__":
    test_copies()
    print("ok")
