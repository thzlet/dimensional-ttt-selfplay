"""
pp2: o jogador 1 forca vitoria (ou ao menos nao perder) em Gamma_3?

1) Relaxacao Maker-Breaker M3(1:2): jogador 1 (Maker) contra um Breaker que marca 2 casas;
2) Busca exata: jogador 1 contra os outros dois jogando juntos contra ele (paranoid);
uso:  python pp2.py   (precisa de gamma.py na mesma pasta)
"""

import json
import random
import time
from itertools import combinations, permutations, product

from gamma import Gamma, coords, index, winning_lines


class Board:
    # tabuleiro 3^n em bits, com as simetrias do hipercubo

    def __init__(self, n):
        self.size = 3 ** n
        self.full = (1 << self.size) - 1
        lines = winning_lines(n)
        self.lines = [sum(1 << c for c in line) for line in lines]
        degree = [sum(m >> c & 1 for m in self.lines) for c in range(self.size)]
        self.order = sorted(range(self.size), key=lambda c: -degree[c])  # centro primeiro
        self.syms = []  # trocar eixos e espelhar eixos: preserva as linhas
        for axes in permutations(range(n)):
            for flips in product((False, True), repeat=n):
                image = []
                for c in range(self.size):
                    p = coords(c, n)
                    image.append(index([2 - p[a] if f else p[a] for a, f in zip(axes, flips)]))
                tables = []
                for start in range(0, self.size, 9):
                    width = min(9, self.size - start)
                    tables.append([sum(1 << image[start + i] for i in range(width) if x >> i & 1)
                                   for x in range(1 << width)])
                self.syms.append(tables)

    def canonical(self, masks):
        # menor representante entre as posicoes simetricas
        best = None
        for tables in self.syms:
            key = 0
            for m in masks:
                image = 0
                for shift, table in enumerate(tables):
                    image |= table[m >> 9 * shift & 511]
                key = key << self.size | image
            if best is None or key < best:
                best = key
        return best

    def threats(self, mine, occupied):
        # bits das casas vazias que completam uma linha de quem tem 'mine'
        result = 0
        for line in self.lines:
            rest = line & ~mine
            if rest and not rest & (rest - 1) and not rest & occupied:
                result |= rest
        return result

    def has_line(self, mine):
        return any(mine & line == line for line in self.lines)

    def moves(self, allowed):
        return [1 << c for c in self.order if allowed >> c & 1]


class MakerBreaker:
    # maker marca 1 casa e Breaker marca 'bias' casas. O Maker completa uma linha?

    def __init__(self, board, bias=2):
        self.b, self.bias, self.memo = board, bias, {}

    def maker(self, mk, br, left):
        # vez do Maker, que ainda tem 'left' jogadas
        b = self.b
        occupied = mk | br
        if left == 0 or occupied == b.full:
            return False
        if b.threats(mk, occupied):
            return True
        if left == 1:
            return False
        key = (b.canonical((mk, br)), left)
        if key not in self.memo:
            self.memo[key] = any(self.breaker(mk | m, br, left - 1)
                                 for m in b.moves(b.full & ~occupied))
        return self.memo[key]

    def breaker(self, mk, br, left):
        b = self.b
        occupied = mk | br
        threats = b.threats(mk, occupied)
        count = bin(threats).count("1")
        if count > self.bias:
            return True
        free = b.moves(b.full & ~occupied & ~threats)
        extra = min(self.bias - count, len(free))  # o resto e obrigado a bloquear
        for choice in combinations(free, extra):
            if not self.maker(mk, br | threats | sum(choice), left):
                return False
        return True


class Paranoid:
    """
    jgador 0 contra todos os outros em coalizao.

    draw_ok=False: o jogador 0 consegue forcar a vitoria?
    draw_ok=True:  o jogador 0 consegue forcar ao menos o empate?
    'left' limita quantas jogadas o jogador 0 ainda pode fazer.
    """

    def __init__(self, board, players, draw_ok=False, shortcuts=True, max_nodes=None):
        self.b, self.players, self.draw_ok = board, players, draw_ok
        self.shortcuts, self.max_nodes = shortcuts, max_nodes
        self.memo, self.nodes = {}, 0

    def solve(self, state, turn=0, left=99):
        b = self.b
        occupied = 0
        for m in state:
            occupied |= m
        if occupied == b.full:
            return self.draw_ok
        if turn == 0 and left == 0:
            return False
        empties = self.b.size - bin(occupied).count("1")
        key = (b.canonical(state), turn, left) if empties > 6 else (state, turn, left)
        if key in self.memo:
            return self.memo[key]
        self.nodes += 1
        if self.max_nodes and self.nodes > self.max_nodes:
            raise TimeoutError("limite de nos atingido")

        allowed = b.full & ~occupied
        value = None
        # os atalhos valem enquanto sobra tabuleiro para uma rodada completa
        if self.shortcuts and empties > self.players:
            threats = [b.threats(m, occupied) for m in state]
            if turn == 0:
                others = 0
                for t in threats[1:]:
                    others |= t
                if threats[0]:
                    value = True
                elif others & (others - 1):  # duas ameacas: nao da para bloquear ambas
                    value = False
                elif others:
                    allowed = others
            else:
                before_me = self.players - turn  # jogadas da coalizao antes do jogador 0
                mine = bin(threats[0]).count("1")
                if any(threats[turn:]):  # eu (ou um aliado depois de mim) vai completar
                    value = False
                elif mine > before_me:
                    value = True
                elif mine == before_me:
                    allowed = threats[0]

        if value is None:
            want = turn == 0  # o jogador 0 quer algum True; a coalizao, algum False
            value = not want
            nxt = (turn + 1) % self.players
            for m in b.moves(allowed):
                child = state[:turn] + (state[turn] | m,) + state[turn + 1:]
                if b.has_line(child[turn]):
                    result = turn == 0
                else:
                    result = self.solve(child, nxt, left - (turn == 0))
                if result == want:
                    value = want
                    break
        self.memo[key] = value
        return value


def test_shortcuts(samples=400):
    # compara a busca com atalhos contra a busca sem atalhos em posicoes finais
    random.seed(1)
    for n, players, depth in ((2, 2, 7), (3, 3, 9), (2, 3, 9)):
        b = Board(n)
        done = 0
        while done < samples:
            moves = random.sample(range(b.size), b.size - depth)
            state = [0] * players
            for i, c in enumerate(moves):
                state[i % players] |= 1 << c
            if any(b.has_line(m) for m in state):
                continue
            turn = len(moves) % players
            for draw_ok in (False, True):
                fast = Paranoid(b, players, draw_ok).solve(tuple(state), turn)
                slow = Paranoid(b, players, draw_ok, shortcuts=False).solve(tuple(state), turn)
                assert fast == slow, (n, players, draw_ok, state, turn)
            done += 1
    # valores conhecidos: o 3x3 classico empata; no 3x3x3 o primeiro vence
    two = Board(2)
    assert not Paranoid(two, 2).solve((0, 0)) and Paranoid(two, 2, True).solve((0, 0))
    assert Paranoid(Board(3), 2).solve((0, 0))
    print("testes ok")


def certify(board, players=3):
    """
    prova independente de que o jogador 1 NAO forca nem o empate.
    usa o motor de gamma.py: tenta TODAS as jogadas do jogador 1 e, para os outros,
    uma resposta sugerida pela busca. Toda partida tem que acabar com vitoria deles.
    """

    search = Paranoid(board, players, draw_ok=True)
    game = Gamma(3)
    seen = {}

    def state():
        return tuple(sum(1 << c for c, p in enumerate(game.board) if p == k)
                     for k in range(players))

    def visit():
        # devolve o maior numero de jogadas ate o fim a partir daqui
        if game.winner is not None:
            assert game.winner != 0, game.history
            return 0
        assert not game.is_over(), game.history
        key = state()
        if key in seen:
            return seen[key]
        if game.player == 0:
            replies = game.legal_moves()
        else:
            replies = [None]
            for c in sorted(game.legal_moves(), key=board.order.index):
                game.play(c)
                good = (game.winner != 0 if game.winner is not None
                        else not search.solve(state(), game.player))
                game.undo()
                if good:
                    replies = [c]
                    break
            assert replies != [None], game.history
        longest = 0
        for c in replies:
            game.play(c)
            longest = max(longest, 1 + visit())
            game.undo()
        seen[key] = longest
        return longest

    longest = visit()
    print(f"certificado ok: {len(seen)} posicoes, partidas de no maximo {longest} jogadas")
    return {"posicoes": len(seen), "max_jogadas": longest}


def minimum_moves(solve, limit):
    for k in range(3, limit + 1):
        start = time.time()
        result = solve(k)
        print(f"  em ate {k} jogadas do jogador 1: {'SIM' if result else 'nao'} "
              f"({time.time() - start:.1f}s)", flush=True)
        if result:
            return k
    return None


def main():
    test_shortcuts()
    board = Board(3)
    out = {}
    print("\n== Relaxacao M3(1:2): o Maker completa uma linha? ==", flush=True)
    mb = MakerBreaker(board)
    out["maker_breaker_min"] = minimum_moves(lambda k: mb.maker(0, 0, k), 9)

    print("\n== Gamma_3: o jogador 1 forca a vitoria contra os outros dois? ==", flush=True)
    search = Paranoid(board, 3)
    out["paranoid_min"] = minimum_moves(lambda k: search.solve((0, 0, 0), 0, k), 9)
    if out["paranoid_min"] is None:
        print("\n== O jogador 1 forca ao menos o empate? ==", flush=True)
        out["forca_empate"] = Paranoid(board, 3, draw_ok=True).solve((0, 0, 0))
        print(out["forca_empate"])
        if not out["forca_empate"]:
            out["certificado"] = certify(board)

    with open("resultados_pp2.json", "w") as f:
        json.dump(out, f)
    print("\n", out)


if __name__ == "__main__":
    main()