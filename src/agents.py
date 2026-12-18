"""
Adversarios de comparacao para Gamma_n: aleatorio, MCTS, maxn, paranoid e Best-Reply Search.
Cada agente eh um objeto com .choose(game) -> casa. Todos usam o motor de gamma.py.
"""

import math
import random

from gamma import Gamma


def terminal_vector(game):
    # resultado como vetor: vencedor +1, demais -1, empate 0
    if game.winner is not None:
        return [1.0 if p == game.winner else -1.0 for p in range(game.n)]
    return [0.0] * game.n


def heuristic(game):
    # vetor de avaliacao: linhas ainda abertas de cada jogador, pesadas pelas pecas ja postas
    score = [0.0] * game.n
    for line in game.lines:
        owners = {game.board[c] for c in line} - {None}
        if len(owners) == 1:
            p = owners.pop()
            score[p] += 4.0 ** sum(game.board[c] == p for c in line)
    total = sum(score)
    if total == 0:
        return [0.0] * game.n
    return [(game.n * x / total - 1.0) / (game.n - 1) for x in score]


def ordered_moves(game):
    moves = game.legal_moves()
    random.shuffle(moves)
    moves.sort(key=lambda c: -len(game.lines_at[c]))  # casas com mais linhas primeiro
    return moves


class RandomAgent:
    name = "random"

    def choose(self, game):
        return random.choice(game.legal_moves())


class MaxN:
    # maxn (Luckhardt e Irani 1986): cada jogador maximiza o proprio valor

    def __init__(self, depth=3):
        self.depth, self.name = depth, f"maxn{depth}"

    def choose(self, game):
        best, best_move = None, None
        for m in ordered_moves(game):
            game.play(m)
            v = self.search(game, self.depth - 1)
            game.undo()
            if best is None or v[game.player] > best[game.player]:
                best, best_move = v, m
        return best_move

    def search(self, game, depth):
        if game.is_over():
            return terminal_vector(game)
        if depth == 0:
            return heuristic(game)
        p, best = game.player, None
        for m in ordered_moves(game):
            game.play(m)
            v = self.search(game, depth - 1)
            game.undo()
            if best is None or v[p] > best[p]:
                best = v
        return best


class Paranoid:
    # paranoid (Sturtevant e Korf 2000): todos os outros jogam contra o jogador da raiz

    def __init__(self, depth=4):
        self.depth, self.name = depth, f"paranoid{depth}"

    def choose(self, game):
        root, best, best_move = game.player, -math.inf, None
        for m in ordered_moves(game):
            game.play(m)
            v = self.search(game, self.depth - 1, root, best, math.inf)
            game.undo()
            if v > best:
                best, best_move = v, m
        return best_move

    def search(self, game, depth, root, alpha, beta):
        if game.is_over():
            return terminal_vector(game)[root]
        if depth == 0:
            return heuristic(game)[root]
        if game.player == root:
            value = -math.inf
            for m in ordered_moves(game):
                game.play(m)
                value = max(value, self.search(game, depth - 1, root, alpha, beta))
                game.undo()
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
        else:
            value = math.inf
            for m in ordered_moves(game):
                game.play(m)
                value = min(value, self.search(game, depth - 1, root, alpha, beta))
                game.undo()
                beta = min(beta, value)
                if alpha >= beta:
                    break
        return value


class BestReply:
    """
    Best-Reply Search (Schadd e Winands 2011)
    Depois de cada jogada da raiz, so UM adversario joga: aquele com a melhor resposta
    contra a raiz. Por isso nao segue a ordem de turnos do Gamma e usa o tabuleiro direto
    """

    def __init__(self, depth=4):
        self.depth, self.name = depth, f"brs{depth}"

    @staticmethod
    def place(game, cell, p):
        game.board[cell] = p
        return any(all(game.board[c] == p for c in line) for line in game.lines_at[cell])

    def choose(self, game):
        self.root = game.player
        best, best_move = -math.inf, None
        for m in ordered_moves(game):
            won = self.place(game, m, self.root)
            v = 1.0 if won else self.search(game, self.depth - 1, False, best, math.inf)
            game.board[m] = None
            if v > best:
                best, best_move = v, m
        return best_move

    def search(self, game, depth, root_turn, alpha, beta):
        empty = [c for c in range(game.size) if game.board[c] is None]
        if not empty:
            return 0.0
        if depth == 0:
            return self.eval(game)
        random.shuffle(empty)
        empty.sort(key=lambda c: -len(game.lines_at[c]))
        if root_turn:
            value = -math.inf
            for m in empty:
                if self.place(game, m, self.root):
                    value = 1.0
                else:
                    value = max(value, self.search(game, depth - 1, False, alpha, beta))
                game.board[m] = None
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
        else:
            value = math.inf
            for m in empty:
                for p in range(game.n):
                    if p == self.root:
                        continue
                    if self.place(game, m, p):
                        v = -1.0
                    else:
                        v = self.search(game, depth - 1, True, alpha, beta)
                    game.board[m] = None
                    value = min(value, v)
                    beta = min(beta, value)
                    if alpha >= beta:
                        return value
                    # (o proximo p reaplica na mesma casa)
        return value

    def eval(self, game):
        class View:  # heuristic() so le board, lines e n
            pass
        v = View()
        v.board, v.lines, v.n = game.board, game.lines, game.n
        return heuristic(v)[self.root]


class MCTS:
    # UCT multijogador: cada no guarda a recompensa media de cada jogador

    name = "mcts"

    def __init__(self, iterations=400, c=1.4):
        self.iterations, self.c = iterations, c
        self.name = f"mcts{iterations}"

    def choose(self, game):
        root = {"N": 0, "W": [0.0] * game.n, "kids": {}, "p": game.player}
        for _ in range(self.iterations):
            path, node, played = [root], root, 0
            while not game.is_over():
                moves = game.legal_moves()
                untried = [m for m in moves if m not in node["kids"]]
                if untried:
                    m = random.choice(untried)
                    node["kids"][m] = {"N": 0, "W": [0.0] * game.n, "kids": {}, "p": None}
                else:
                    p = node["p"]
                    m = max(node["kids"], key=lambda k: self.uct(node, node["kids"][k], p))
                game.play(m)
                played += 1
                node = node["kids"][m]
                node["p"] = game.player
                path.append(node)
                if untried:
                    break
            while not game.is_over():
                game.play(random.choice(game.legal_moves()))
                played += 1
            if game.winner is None:
                reward = [0.5] * game.n
            else:
                reward = [1.0 if p == game.winner else 0.0 for p in range(game.n)]
            for _ in range(played):
                game.undo()
            for nd in path:
                nd["N"] += 1
                for p in range(game.n):
                    nd["W"][p] += reward[p]
        return max(root["kids"], key=lambda k: root["kids"][k]["N"])

    def uct(self, parent, child, p):
        # p e quem escolhe a jogada entre os filhos de 'parent'
        return child["W"][p] / child["N"] + self.c * math.sqrt(math.log(parent["N"]) / child["N"])
