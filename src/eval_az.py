"""Avalia redes AlphaZero treinadas.

Modo padrao: 1 AlphaZero contra 2 jogadores IGUAIS de cada baseline, nos 3 assentos.
Sem empates, o acaso da 33,3% de vitorias; a tabela traz o intervalo de confianca de 95%.

Uso:  python eval_az.py --n 3 --models az_n3_it25.pt az_n3_it50.pt az_n3.pt --games 40
      python eval_az.py --n 3 --models az_n3.pt --round-robin --games 10   (torneio entre todos)
"""
import argparse
import math
import random
import time

import az
from agents import BestReply, MaxN, MCTS, Paranoid
from gamma import Gamma
from tournament import show, tournament

def wilson(k, total, z=1.96):
    p = k / total
    d = 1 + z * z / total
    c = p + z * z / (2 * total)
    m = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (c - m) / d, (c + m) / d

def versus(agent_factory, opponent_factory, n, games_per_seat):
    wins = draws = total = 0
    for seat in range(n):
        for _ in range(games_per_seat):
            agents = [opponent_factory() for _ in range(n)]
            agents[seat] = agent_factory()
            game = Gamma(n)
            while not game.is_over():
                game.play(agents[game.player].choose(game))
            wins += game.winner == seat
            draws += game.winner is None
            total += 1
    return wins, draws, total

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--games", type=int, default=40, help="partidas por assento (e por baseline)")
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--round-robin", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    baselines = {
        "mcts": lambda: MCTS(300),
        "maxn": lambda: MaxN(2),
        "paranoid": lambda: Paranoid(3),
        "brs": lambda: BestReply(3),
    }
    chance = 1 / a.n
    for path in a.models:
        net = az.load(path, a.n)
        make = lambda: az.AZAgent(net, a.sims)
        print(f"\n== {path} (acaso = {chance:.1%}) ==", flush=True)
        if a.round_robin:
            show(tournament({"alphazero": make, **baselines}, a.n, games_per_seating=a.games))
            continue
        for name, factory in baselines.items():
            t = time.time()
            w, d, total = versus(make, factory, a.n, a.games)
            lo, hi = wilson(w, total)
            print(f"  contra 2x {name:9s} vitorias {w / total:5.1%}  IC95% [{lo:5.1%}, {hi:5.1%}]  "
                  f"empates {d}  ({total} partidas, {time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
