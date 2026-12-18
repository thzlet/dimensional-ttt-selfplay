"""
Avalia um AlphaZero treinado contra os baselines (todos os trios e assentos)
Uso:  python eval_az.py --n 3 --model az_n3.pt --games 10
"""

import argparse
import time

import az
from agents import BestReply, MaxN, MCTS, Paranoid
from tournament import show, tournament

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3)
ap.add_argument("--model", required=True)
ap.add_argument("--games", type=int, default=10, help="partidas por combinacao de assentos")
ap.add_argument("--sims", type=int, default=50)
a = ap.parse_args()

net = az.load(a.model, a.n)
pool = {
    "alphazero": lambda: az.AZAgent(net, a.sims),
    "mcts": lambda: MCTS(300),
    "maxn": lambda: MaxN(2),
    "paranoid": lambda: Paranoid(3),
    "brs": lambda: BestReply(3),
}
t = time.time()
show(tournament(pool, a.n, games_per_seating=a.games))
print(f"({time.time() - t:.0f}s)")
