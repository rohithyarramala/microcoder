"""Build retrieve-then-edit training examples (leave-one-out, training data only).

For every generation training example, retrieve the most similar OTHER training example (TF-IDF over
the instruction; examples with an identical instruction are excluded) and write
  instr, broken = that example's code renamed to the request's signature, err = "retrieved example", code
in the repair-triple format, so the model learns to keep what is right in a retrieved example and fix
what is not (names, constants, or the whole body if the wrong task was retrieved).

python scripts/build_retedit.py -> data/train_retedit.jsonl
"""
import json, math, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from baseline_retrieval import toks, rename

MARK = "retrieved example"
train = [json.loads(x) for x in open("data/train_gen.jsonl")]
docs = [toks(r["instr"]) for r in train]
N = len(docs); df = Counter(t for d in docs for t in set(d))
def vec(d):
    c = Counter(d); v = {t: (1 + math.log(n)) * math.log((1 + N) / (1 + df.get(t, 0))) for t, n in c.items()}
    z = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {t: x / z for t, x in v.items()}
V = [vec(d) for d in docs]
post = defaultdict(list)
for i, v in enumerate(V):
    for t, x in v.items(): post[t].append((i, x))
out = open("data/train_retedit.jsonl", "w"); same = 0
for i, v in enumerate(V):
    sc = defaultdict(float)
    for t, x in v.items():
        for j, y in post[t]: sc[j] += x * y
    best = max((j for j in sc if train[j]["instr"] != train[i]["instr"]), key=lambda j: sc[j])
    same += train[best]["family"] == train[i]["family"]
    out.write(json.dumps(dict(instr=train[i]["instr"], broken=rename(train[best]["code"], train[i]["instr"]),
                              err=MARK, code=train[i]["code"], family=train[i]["family"])) + "\n")
print(f"wrote {N} retrieve-edit examples; retrieved same family for {100*same/N:.1f}%")
