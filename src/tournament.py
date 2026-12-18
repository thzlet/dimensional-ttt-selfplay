"""
Torneio em Gamma_n: todos os assentos sao alternados para tirar a vantagem de jogar primeiro
Uso:  python tournament.py
"""

import random
import time
from itertools import permutations

from agents import BestReply, MaxN, MCTS, Paranoid
from gamma import Gamma


def play_game(agents, n):
    game = Gamma(n)
    while not game.is_over():
        game.play(agents[game.player].choose(game))
    return game.winner


def tournament(factories, n, games_per_seating=4, seed=0):
    # factories: dict nome -> funcao que cria o agente. Retorna vitorias/empates/derrotas
    random.seed(seed)
    names = list(factories)
    stats = {k: {"win": 0, "draw": 0, "loss": 0, "by_seat": [0] * n, "games": 0} for k in names}
    for seating in permutations(names, n):
        for _ in range(games_per_seating):
            agents = [factories[k]() for k in seating]
            w = play_game(agents, n)
            for seat, k in enumerate(seating):
                stats[k]["games"] += 1
                if w is None:
                    stats[k]["draw"] += 1
                elif w == seat:
                    stats[k]["win"] += 1
                    stats[k]["by_seat"][seat] += 1
                else:
                    stats[k]["loss"] += 1
    return stats


def show(stats):
    for k, s in stats.items():
        g = s["games"]
        print(f"  {k:10s} vitorias {s['win']/g:5.1%}  empates {s['draw']/g:5.1%}  "
              f"derrotas {s['loss']/g:5.1%}  ({g} partidas)")


if __name__ == "__main__":
    pool = {
        "mcts": lambda: MCTS(300),
        "maxn": lambda: MaxN(2),
        "paranoid": lambda: Paranoid(3),
        "brs": lambda: BestReply(3),
    }
    print("== Gamma_3: 4 adversarios, todos os trios e todos os assentos ==")
    t = time.time()
    show(tournament(pool, 3, games_per_seating=2))
    print(f"({time.time() - t:.0f}s)")
