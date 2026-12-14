"""W8 offline analysis (A5 statistic, A6 'rounds 1-3 dropped and kept'). Reads trajectories.jsonl from the run
tarball; low CPU. Usage: python3.12 -I w8/analyse.py <trajectories.jsonl>"""
import json, math, sys

GROUPS = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 20)]


def gidx(r):
    for i, (a, b) in enumerate(GROUPS):
        if a <= r <= b:
            return i
    return None


def table(cells):
    out, mz = [], 0.0
    for row in cells:
        n = sum(row)
        if n == 0:
            out.append(None)
            continue
        sd = math.sqrt(n * 0.1 * 0.9)
        z = [(c - n * 0.1) / sd for c in row]
        out.append((n, max(abs(x) for x in z), z))
        mz = max(mz, max(abs(x) for x in z))
    return mz, out


def run(path, min_round):
    cells = {a: [[0] * 10 for _ in GROUPS] for a in ("sjdpac", "ar")}
    for line in open(path):
        r = json.loads(line)
        for i in range(len(r["tok"])):
            rnd = r["round"][i]
            if rnd < min_round:
                continue
            g = gidx(rnd) if r["arm"] == "sjdpac" else r["group"][i]
            if g is None:
                continue
            u = r["F"][i] + r["U"][i] * r["px"][i]
            cells[r["arm"]][g][min(int(u * 10), 9)] += 1
    return cells


if __name__ == "__main__":
    p = sys.argv[1]
    for label, mr in (("kept (all rounds)", 1), ("rounds 1-3 dropped", 4)):
        print(f"== {label}")
        for arm in ("sjdpac", "ar"):
            mz, rows = table(run(p, mr)[arm])
            print(f"  {arm}: max|z| over cells = {mz:.3f}")
            for (a, b), row in zip(GROUPS, rows):
                if row:
                    print(f"    rounds {a}-{b} n {row[0]:6d} max|z| {row[1]:.2f}  z " + " ".join(f"{x:+.1f}" for x in row[2]))
