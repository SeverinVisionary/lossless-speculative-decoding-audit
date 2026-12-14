"""SWEEP row 8 (VSpark, arXiv 2611.22666v1) S3 toy: greedy tree verification with continuation reuse (AI-prepared).

The claim is greedy (App. B.7: "under exact arithmetic, greedy verification preserves the target's autoregressive
output"), so the test is exact token-sequence equality with AR greedy, per case; TV is 0 or 1 per case.
Target: a deterministic next-token rule argmax_t f(history, t) over a small vocabulary, where history is the FULL
token history (prompt + committed + tree path), standing in for StarVLA's history-dependent repetition penalty
(targets.py L359-370) and for any position/prefix dependence. Exact integers, no floats.
Arms:
  AR    : targets.py Target.generate L89-93 (first token from the prefill, stop at end id or max_tokens).
  code  : decode.py generate L16-56 re-typed, with tree.prune L37-43, tree.insert L108-150, tree.continuations
          L153-173 re-typed verbatim; the draft tree from build() (L56-81) is replaced by a random candidate tree
          (parents precede children, distinct child tokens, scores non-increasing along paths) since build only
          chooses candidates. Target predictions at node i use history = prompt + output[:-1] + path(i)
          (decode.py L33, targets.py L362-363).
  broken: same as code but predictions computed from the node's parent history (an off-by-one), to show the toy
          detects a real indexing error.
"""
import math
import random


class Tree:
    def __init__(self, tokens, parents, depths, scores):
        self.tokens, self.parents, self.depths, self.scores = tokens, parents, depths, scores

    def children(self, node):
        return [i for i, p in enumerate(self.parents) if p == node]

    def path(self, node):
        out = []
        while node >= 0:
            out.append(self.tokens[node]); node = self.parents[node]
        return out[::-1]


def prune(tokens, parents, depths, scores, budget):  # tree.py L37-43
    chosen = sorted(sorted(range(1, len(tokens)), key=lambda i: (-scores[i], i))[:max(0, budget - 1)])
    selected = [0] + chosen
    index = {old: new for new, old in enumerate(selected)}
    return Tree([tokens[i] for i in selected], [-1] + [index[parents[i]] for i in chosen],
                [depths[i] for i in selected], [scores[i] for i in selected])


def insert(tree, chains, budget):  # tree.py L108-150
    chains = [list(c) for c in chains if c]
    if not chains:
        return tree

    def child(parents_, tokens_, node, token):
        return next((i for i, p in enumerate(parents_) if p == node and tokens_[i] == token), None)

    def missing(t):
        new = set()
        for chain in chains:
            node = 0
            for d, token in enumerate(chain):
                nxt = child(t.parents, t.tokens, node, token)
                if nxt is None:
                    new.update(tuple(chain[:e + 1]) for e in range(d, len(chain))); break
                node = nxt
        return new

    keep, pruned = budget - len(missing(tree)), tree
    for _ in range(4):
        pruned = prune(tree.tokens, tree.parents, tree.depths, tree.scores, max(1, keep)) if len(tree.tokens) > keep else tree
        overflow = len(pruned.tokens) + len(missing(pruned)) - budget
        if overflow <= 0:
            break
        keep -= overflow
    tokens, parents, depths, scores = map(list, (pruned.tokens, pruned.parents, pruned.depths, pruned.scores))
    for chain in chains:
        node = 0
        for token in chain:
            nxt = child(parents, tokens, node, token)
            if nxt is None:
                if len(tokens) >= budget:
                    break
                tokens.append(token); parents.append(node); depths.append(depths[node] + 1)
                scores.append(scores[node] + math.log(.5)); nxt = len(tokens) - 1
            node = nxt
    return Tree(tokens, parents, depths, scores)


def continuations(tree, predictions, end, correction, end_ids, max_length=7):  # tree.py L153-173
    siblings = sorted((i for i in tree.children(end) if tree.tokens[i] != correction), key=lambda i: (-tree.scores[i], i))
    if correction in end_ids or not siblings:
        return []
    chains = []
    for node in siblings:
        chain = []
        while len(chain) < max_length:
            token = predictions[node]; chain.append(token)
            node = next((i for i in tree.children(node) if tree.tokens[i] == token), None)
            if node is None:
                break
        stop = next((i for i, t in enumerate(chain) if t in end_ids), None)
        chains.append(chain if stop is None else chain[:stop + 1])
    return chains


def make_target(seed, V):
    def nxt(history):
        h = hash((seed,) + tuple(history))  # deterministic within a run (ints/tuples; PYTHONHASHSEED irrelevant for ints)
        r = random.Random(h)
        vals = [r.randint(0, 50) for _ in range(V)]
        # repetition-penalty-like dependence on presence in the history
        vals = [v - 20 if t in history else v for t, v in enumerate(vals)]
        return max(range(V), key=lambda t: (vals[t], -t))
    return nxt


def ar(nxt, prompt, end_ids, max_tokens):  # targets.py L89-93
    tokens = []
    for step in range(max_tokens):
        token = nxt(prompt + tokens); tokens.append(token)
        if token in end_ids or step + 1 == max_tokens:
            break
    return tokens


def random_tree(rng, root, V, depth, budget):
    tokens, parents, depths, scores = [root], [-1], [0], [0.]
    frontier = [0]
    for d in range(depth):
        new = []
        for p in frontier:
            for t in rng.sample(range(V), rng.randint(0, min(3, V))):
                tokens.append(t); parents.append(p); depths.append(d + 1); scores.append(scores[p] - rng.random() * 2)
                new.append(len(tokens) - 1)
        frontier = new[:4]
        if not frontier: break
    return prune(tokens, parents, depths, scores, budget)


def spec(nxt, prompt, end_ids, max_tokens, rng, V, reuse=True, broken=False, depth=4, nodes=12):
    pending = nxt(prompt)                                   # decode.py L16
    output, chains = [pending], []
    done = lambda: output[-1] in end_ids or len(output) >= max_tokens  # L19-20
    while not done():
        tree = random_tree(rng, pending, V, min(depth, max_tokens - len(output)), nodes)  # stands in for L26-27
        if reuse and chains:
            tree = insert(tree, [c[:max_tokens - len(output)] for c in chains], nodes)  # L28-29
        committed = output[:-1]
        if broken:
            predictions = [nxt(prompt + committed + tree.path(i)[:-1]) for i in range(len(tree.tokens))]
        else:
            predictions = [nxt(prompt + committed + tree.path(i)) for i in range(len(tree.tokens))]  # L33
        path, current = [0], 0
        while len(output) < max_tokens:                     # L35-43
            child = next((i for i in tree.children(current) if tree.tokens[i] == predictions[current]), None)
            if child is None:
                break
            output.append(tree.tokens[child]); path.append(child); current = child
            if output[-1] in end_ids:
                break
        chains = continuations(tree, predictions, current, predictions[current], end_ids) if reuse else []  # L44
        if not done():                                      # L48-50
            pending = predictions[current]; output.append(pending)
    return output


if __name__ == "__main__":
    rng = random.Random(8)
    mism = {"code": 0, "code_noreuse": 0, "broken": 0}; n = 200; accepted = 0
    for case in range(n):
        V = rng.randint(3, 6); end_ids = (V - 1,); max_tokens = rng.randint(3, 12)
        nxt = make_target(case, V); prompt = [rng.randrange(V - 1) for _ in range(2)]
        ref = ar(nxt, prompt, end_ids, max_tokens)
        for arm, kw in (("code", {}), ("code_noreuse", {"reuse": False}), ("broken", {"broken": True})):
            out = spec(nxt, prompt, end_ids, max_tokens, random.Random(case * 7 + 1), V, **kw)
            mism[arm] += out != ref
    print(f"{n} random cases: sequence mismatches vs AR greedy: code {mism['code']}, code without reuse "
          f"{mism['code_noreuse']}, broken-indexing control {mism['broken']}")
