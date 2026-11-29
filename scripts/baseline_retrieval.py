"""Zero-parameter retrieval baseline: nearest training instruction -> its reference code, renamed.

For each test request, find the most similar instruction in the generation training set (TF-IDF over
word unigrams+bigrams, cosine), copy that example's reference code, and rename its function and
arguments to the name and arguments in the request's signature (the same signature regex as signature
anchoring). Scored with the paper's unit tests. Variants:
  raw    - match on the full instruction text
  masked - function/argument names in the request are replaced by placeholders before matching,
           so only the task description is used

python scripts/baseline_retrieval.py [--limit N]   -> results/baseline_retrieval/summary.json
"""
import argparse, json, math, os, re, sys
from collections import Counter
sys.path.insert(0, ".")
from microcoder.infer import SIG
from microcoder.sandbox import run_tests, syntax_error
from microcoder.evaluate import wilson

WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?")

def toks(text):
    w = [t.lower() for t in WORD.findall(text)]
    return w + [a + " " + b for a, b in zip(w, w[1:])]

def mask(instr):
    m = SIG.search(instr)
    if not m: return instr
    names = [m.group(1)] + [a.strip() for a in m.group(2).split(",") if a.strip()]
    for n in sorted(set(names), key=len, reverse=True):
        instr = re.sub(r"\b%s\b" % re.escape(n), "NAME", instr)
    return instr

class TfIdf:
    def __init__(self, docs):
        self.df = Counter(t for d in docs for t in set(d)); self.N = len(docs)
        self.vecs = [self.vec(d) for d in docs]
    def vec(self, d):
        c = Counter(d); v = {t: (1 + math.log(n)) * math.log((1 + self.N) / (1 + self.df.get(t, 0))) for t, n in c.items()}
        z = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / z for t, x in v.items()}
    def best(self, d):
        q = self.vec(d)
        return max(range(self.N), key=lambda i: sum(x * self.vecs[i].get(t, 0.0) for t, x in q.items()))

def rename(code, instr):
    m = SIG.search(instr); d = re.search(r"def\s+(\w+)\s*\(([^)]*)\)", code)
    if not m or not d: return code
    new = [m.group(1)] + [a.strip() for a in m.group(2).split(",") if a.strip()]
    old = [d.group(1)] + [a.strip().split("=")[0].strip() for a in d.group(2).split(",") if a.strip()]
    mp = dict(zip(old, new)) if len(old) == len(new) else {old[0]: new[0]}
    tmp = {o: f"__R{i}__" for i, o in enumerate(mp)}
    for o, t in tmp.items(): code = re.sub(r"\b%s\b" % re.escape(o), t, code)
    for o, t in tmp.items(): code = code.replace(t, mp[o])
    return code

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    train = [json.loads(x) for x in open("data/train_gen.jsonl")]
    index_bytes = sum(len(r["instr"].encode()) + len(r["code"].encode()) for r in train)
    out = dict(method="retrieval (TF-IDF nearest training example, renamed)", n_train=len(train),
               index_bytes_raw_text=index_bytes, splits={})
    for variant in ("raw", "masked"):
        prep = mask if variant == "masked" else (lambda s: s)
        idx = TfIdf([toks(prep(r["instr"])) for r in train])
        for split in ("test_id", "test_ood"):
            tasks = [json.loads(x) for x in open(f"data/{split}.jsonl")]
            if a.limit: tasks = tasks[:a.limit]
            valid = passed = same_family = 0; rows = []
            for i, t in enumerate(tasks):
                j = idx.best(toks(prep(t["instr"])))
                code = rename(train[j]["code"], t["instr"])
                ok = syntax_error(code) is None; valid += ok
                p = ok and run_tests(code, t["fn"], t["tests"], t["expected"])[0]; passed += bool(p)
                same_family += train[j]["family"] == t["family"]
                rows.append(dict(i=i, family=t["family"], matched=train[j]["family"], passed=bool(p), code=code))
            n = len(tasks)
            out["splits"].setdefault(variant, {})[split] = dict(
                n=n, valid_pct=round(100 * valid / n, 1), pass_pct=round(100 * passed / n, 1),
                pass_ci=wilson(passed, n), matched_same_family_pct=round(100 * same_family / n, 1))
            os.makedirs("results/baseline_retrieval", exist_ok=True)
            if not a.limit:
                with open(f"results/baseline_retrieval/{variant}_{split}.jsonl", "w") as f:
                    for r in rows: f.write(json.dumps(r) + "\n")
            print(variant, split, out["splits"][variant][split])
    if not a.limit:
        json.dump(out, open("results/baseline_retrieval/summary.json", "w"), indent=1)

if __name__ == "__main__":
    main()
