"""Retrieve-then-edit evaluation. Without --msg (probe, no retraining): give the retrieved training code to the existing model as the faulty draft in
its repair prompt, with a constant placeholder message, and let it rewrite. Compares with retrieval alone.

python scripts/probe_retrieve_edit.py ckpt/s_s0.pt [--limit N] [--split test_id]
"""
import argparse, json, sys
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import torch
from microcoder.evaluate import load_model
from microcoder.tok import Tok
from microcoder.infer import Generator, signature_prefix
from microcoder.dataset import prompt_repair
from microcoder.sandbox import run_tests, syntax_error

ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--split", default="test_id"); ap.add_argument("--msg", default="SyntaxError")
ap.add_argument("--save", default=None); a = ap.parse_args()
torch.set_num_threads(1)
m, ck = load_model(a.ckpt); gen = Generator(m, Tok(ck["args"]["tok"]))
tasks = [json.loads(x) for x in open(f"data/{a.split}.jsonl")]
ret = [json.loads(x) for x in open(f"results/baseline_retrieval/raw_{a.split}.jsonl")]
if a.limit: tasks, ret = tasks[:a.limit], ret[:a.limit]
both = ret_only = edit_only = neither = 0; rows = []
for t, r in zip(tasks, ret):
    pre = signature_prefix(t["instr"])
    out = gen(prompt_repair(t["instr"], r["code"], a.msg) + pre)
    code = None if out is None else pre + out
    ok = code is not None and syntax_error(code) is None and run_tests(code, t["fn"], t["tests"], t["expected"])[0]
    rp = r["passed"]; rows.append(dict(i=t.get("i", len(rows)), family=t["family"], passed=bool(ok), retrieval_passed=rp, code=code))
    both += ok and rp; ret_only += rp and not ok; edit_only += ok and not rp; neither += not ok and not rp
n = len(tasks)
print(f"{a.split} n={n}: retrieval {100*(both+ret_only)/n:.1f}%  retrieve+edit {100*(both+edit_only)/n:.1f}%  "
      f"(edit fixed {edit_only}, edit broke {ret_only})")
if a.save:
    import os; os.makedirs(os.path.dirname(a.save), exist_ok=True)
    with open(a.save, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
