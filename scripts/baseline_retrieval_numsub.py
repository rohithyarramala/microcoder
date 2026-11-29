"""Retrieval + rule-based number substitution (strong non-learned baseline).

Like baseline_retrieval.py (raw), then: numbers that appear in the retrieved training instruction are
mapped, in order of appearance, to the numbers in the test instruction (only when both have the same
count), and replaced in the retrieved code (also their negatives).

python scripts/baseline_retrieval_numsub.py -> results/baseline_retrieval_numsub/summary.json
"""
import json, os, re, sys
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from baseline_retrieval import TfIdf, toks, rename
from microcoder.sandbox import run_tests, syntax_error
from microcoder.evaluate import wilson

NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
def nums(s): return NUM.findall(s)

def subst(code, src_instr, dst_instr):
    a, b = nums(src_instr), nums(dst_instr)
    if not a or len(a) != len(b): return code
    mp = {}
    for x, y in zip(a, b):
        mp.setdefault(x, y)
        if not x.startswith("-"): mp.setdefault("-" + x, "-" + y if not y.startswith("-") else y[1:])
    return NUM.sub(lambda m: mp.get(m.group(0), m.group(0)), code)

train = [json.loads(x) for x in open("data/train_gen.jsonl")]
idx = TfIdf([toks(r["instr"]) for r in train])
out = dict(method="retrieval + number substitution", splits={})
os.makedirs("results/baseline_retrieval_numsub", exist_ok=True)
for split in ("test_id", "test_ood"):
    tasks = [json.loads(x) for x in open(f"data/{split}.jsonl")]
    passed = 0; rows = []
    for i, t in enumerate(tasks):
        j = idx.best(toks(t["instr"]))
        code = subst(rename(train[j]["code"], t["instr"]), train[j]["instr"], t["instr"])
        p = syntax_error(code) is None and run_tests(code, t["fn"], t["tests"], t["expected"])[0]
        passed += bool(p); rows.append(dict(i=i, passed=bool(p), code=code))
    n = len(tasks)
    out["splits"][split] = dict(n=n, pass_pct=round(100 * passed / n, 1), pass_ci=wilson(passed, n))
    with open(f"results/baseline_retrieval_numsub/{split}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(split, out["splits"][split])
json.dump(out, open("results/baseline_retrieval_numsub/summary.json", "w"), indent=1)
