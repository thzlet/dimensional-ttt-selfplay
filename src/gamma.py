"""
gamma_n: jogo da velha com n jogadores no tabuleiro 3^n;
casa = inteiro de 0 a 3^n - 1; suas coordenadas sao os digitos na base 3;
jogadores = 0..n-1, jogando em rodizio. vence quem completar uma linha;
"""

from itertools import product

def coords(cell, n):
    return tuple(cell // 3 ** i % 3 for i in range(n))


def index(point):
    return sum(v * 3 ** i for i, v in enumerate(point))


def winning_lines(n):
    # todas as linhas geometricas: cada coordenada e fixa (0,1,2), sobe ou desce;
    lines = set()
    for pattern in product((0, 1, 2, "+", "-"), repeat=n):
        if "+" not in pattern and "-" not in pattern:
            continue
        cells = (index([t if p == "+" else 2 - t if p == "-" else p for p in pattern])
                 for t in range(3))
        lines.add(tuple(sorted(cells)))  # o set remove a linha lida ao contrario
    return sorted(lines)


class Gamma:
    # estado do jogo. base para as buscas e para o self-play;

    def __init__(self, n):
        self.n = n
        self.size = 3 ** n
        self.lines = winning_lines(n)
        self.lines_at = [[] for _ in range(self.size)]
        for line in self.lines:
            for c in line:
                self.lines_at[c].append(line)
        self.reset()

    def reset(self):
        self.board = [None] * self.size
        self.history = []
        self.winner = None

    @property
    def player(self):
        return len(self.history) % self.n

    def legal_moves(self):
        if self.winner is not None:
            return []
        return [c for c in range(self.size) if self.board[c] is None]

    def is_over(self):
        return self.winner is not None or len(self.history) == self.size

    def play(self, cell):
        if self.winner is not None or self.board[cell] is not None:
            raise ValueError(f"jogada ilegal: {cell}")
        p = self.player
        self.board[cell] = p
        self.history.append(cell)
        # so as linhas que passam pela casa jogada podem ter sido completadas
        if any(all(self.board[c] == p for c in line) for line in self.lines_at[cell]):
            self.winner = p

    def undo(self):
        self.board[self.history.pop()] = None
        self.winner = None  # so a ultima jogada pode ter vencido