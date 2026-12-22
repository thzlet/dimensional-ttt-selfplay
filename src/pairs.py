"""Baselines uns contra os outros em Gamma_3: X contra 2 copias de Y, assentos rotacionados,
primeiros 'random_plies' lances sorteados. Uso: python pairs.py --games 100 --out pairs.json"""

import argparse, json, random, time
from itertools import permutations
from multiprocessing import Pool
from agents import BestReply, MaxN, MCTS, Paranoid
from eval_az import versus, wilson

F = {"mcts": lambda: MCTS(300), "maxn": lambda: MaxN(2),
     "paranoid": lambda: Paranoid(3), "brs": lambda: BestReply(3)}

def job(args):
    x, y, games, plies, seed = args
    random.seed(seed)
    t = time.time()
    w, d, tot, dist = versus(F[x], F[y], 3, games, plies)
    return dict(x=x, y=y, wins=w, draws=d, total=tot, distinct=dist, secs=round(time.time() - t))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--random-plies", type=int, default=4)
    ap.add_argument("--out", default="pairs.json")
    a = ap.parse_args()
    jobs = [(x, y, a.games, a.random_plies, 1000 + i) for i, (x, y) in enumerate(permutations(F, 2))]
    res = []
    with Pool(2) as p:
        for r in p.imap_unordered(job, jobs):
            lo, hi = wilson(r["wins"], r["total"])[:2] if isinstance(wilson(r["wins"], r["total"]), tuple) else (0, 0)
            r["ci"] = [lo, hi]
            res.append(r)
            print(r, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
