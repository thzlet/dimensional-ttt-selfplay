"""
pp1: contagens exatas, empates balanceados e numero cromatico de gamma_n;
uso: pip install python-sat e depoispython pp1.py;
"""

import json
import time
from collections import Counter
from itertools import combinations

from pysat.card import CardEnc, EncType
from pysat.solvers import Solver

from gamma import Gamma, coords, winning_lines


def turn_counts(cells, players):
    # quantas casas cada jogador ocupa se o tabuleiro encher
    q, r = divmod(cells, players)
    return [q + (p < r) for p in range(players)]


def find_coloring(d, colors, balanced):
    # coloracao de 3^d sem linha monocromatica (SAT). None = nao existe
    size = 3 ** d
    var = lambda cell, color: cell * colors + color + 1
    clauses = []
    for cell in range(size):
        clauses.append([var(cell, k) for k in range(colors)])
        clauses += [[-var(cell, a), -var(cell, b)] for a, b in combinations(range(colors), 2)]
    for line in winning_lines(d):
        clauses += [[-var(c, k) for c in line] for k in range(colors)]
    if balanced:
        top = size * colors
        for k, total in enumerate(turn_counts(size, colors)):
            enc = CardEnc.equals([var(c, k) for c in range(size)], total,
                                 top_id=top, encoding=EncType.seqcounter)
            clauses += enc.clauses
            top = max(top, enc.nv)
    elif colors > 1:
        clauses.append([var(0, 0)])  # sem balanceamento, as cores sao intercambiaveis
    with Solver(name="cadical153", bootstrap_with=clauses) as solver:
        if not solver.solve():
            return None
        true = set(solver.get_model())
    return [next(k for k in range(colors) if var(c, k) in true) for c in range(size)]


def check_coloring(coloring, d):
    # conferencia independente do SAT
    return all(len({coloring[c] for c in line}) > 1 for line in winning_lines(d))


def check_as_game(coloring, n):
    # joga a coloracao como partida: tem que encher o tabuleiro sem vencedor
    game = Gamma(n)
    queues = [[c for c, k in enumerate(coloring) if k == p] for p in range(n)]
    for turn in range(game.size):
        game.play(queues[turn % n].pop())
    return game.winner is None and game.is_over()


def count_checks(n):
    lines = winning_lines(n)
    assert len(lines) == (5 ** n - 3 ** n) // 2
    degree = Counter(c for line in lines for c in line)
    for cell in range(3 ** n):
        m = coords(cell, n).count(1)  # coordenadas no meio
        assert degree[cell] == (3 ** m - 1) // 2 + 2 ** (n - m) - 1
    return len(lines)


def count_draws_2p():
    # Forca bruta no 3x3: posicoes finais empatadas (5 casas X, 4 casas O)
    lines = winning_lines(2)
    total = 0
    for x in combinations(range(9), 5):
        colors = [0 if c in x else 1 for c in range(9)]
        total += all(len({colors[c] for c in line}) > 1 for line in lines)
    return total


def main(max_n=6, max_d=6):
    results = {"linhas": {}, "empates": {}, "chi": {}}

    print("== Contagens (conferidas contra as formulas) ==")
    for n in range(2, max_n + 1):
        results["linhas"][n] = count_checks(n)
        print(f"n={n}: {3 ** n} casas, {results['linhas'][n]} linhas")
    results["empates_3x3"] = count_draws_2p()
    print(f"empates distintos no 3x3 classico: {results['empates_3x3']}")

    print("\n== Empate balanceado em Gamma_n ==")
    for n in range(2, max_n + 1):
        start = time.time()
        coloring = find_coloring(n, n, balanced=True)
        if coloring:
            assert check_coloring(coloring, n) and check_as_game(coloring, n)
            assert [coloring.count(p) for p in range(n)] == turn_counts(3 ** n, n)
        results["empates"][n] = coloring
        print(f"n={n}: {'existe' if coloring else 'NAO existe'} "
              f"{turn_counts(3 ** n, n)} ({time.time() - start:.1f}s)")

    print("\n== Numero cromatico (menos cores sem linha monocromatica) ==")
    for d in range(1, max_d + 1):
        colors = 2
        while (coloring := find_coloring(d, colors, balanced=False)) is None:
            colors += 1
        assert check_coloring(coloring, d)
        results["chi"][d] = colors
        print(f"d={d}: chi={colors}")

    with open("resultados_pp1.json", "w") as f:
        json.dump(results, f)
    print("\nSalvo em resultados_pp1.json")


if __name__ == "__main__":
    main()