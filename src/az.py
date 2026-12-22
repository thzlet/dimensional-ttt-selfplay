"""AlphaZero multijogador para Gamma_n (Petosa e Balch 2019, adaptado).

Diferencas para o AlphaZero de dois jogadores:
  - a rede preve UM valor por jogador (vetor), nao um escalar;
  - a busca em arvore rotaciona entre os n jogadores e cada um maximiza o proprio valor;
  - o alvo de treino e o vetor de resultados (vencedor +1, demais -1, empate 0).

Uso (treino):  python az.py --n 3 --iterations 40 --games 20 --sims 60 --out az_n3.pt
Retoma sozinho se o arquivo --out ja existir 
"""
import argparse
import math
import os
import random
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from itertools import permutations, product

torch.set_num_threads(1)  # a rede e minuscula: 1 thread e mais rapido e evita travar quando ha varios processos

from agents import BestReply, MaxN, MCTS, Paranoid
from gamma import Gamma, coords, index


def encode(game):
    """Planos relativos a quem joga: [pecas de quem joga, do proximo, do seguinte, ...]."""
    n, me = game.n, game.player
    x = np.zeros((n, game.size), dtype=np.float32)
    for c, p in enumerate(game.board):
        if p is not None:
            x[(p - me) % n, c] = 1.0
    return x.reshape(-1)


def symmetries(n):
    """As n! * 2^n simetrias do tabuleiro (trocar eixos, espelhar eixos): preservam as linhas.

    Cada uma e um vetor 'image' tal que a casa c vai para a casa image[c].
    """
    result = []
    for axes in permutations(range(n)):
        for flips in product((False, True), repeat=n):
            image = [index([2 - p[a] if f else p[a] for a, f in zip(axes, flips)])
                     for p in (coords(c, n) for c in range(3 ** n))]
            result.append(np.array(image))
    return result


def augment(x, pi, image, n):
    """Aplica uma simetria ao estado (n planos) e ao alvo da politica."""
    out_x = np.empty_like(x).reshape(n, -1)
    out_x[:, image] = x.reshape(n, -1)
    out_pi = np.empty_like(pi)
    out_pi[image] = pi
    return out_x.reshape(-1), out_pi


class Net(nn.Module):
    """MLP residual: serve para qualquer n (3^n casas), sem depender de convolucao n-dimensional."""

    def __init__(self, n, width=128, blocks=3):
        super().__init__()
        self.n, self.cells = n, 3 ** n
        self.inp = nn.Linear(n * self.cells, width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.Linear(width, width), nn.ReLU(),
                                                  nn.Linear(width, width)) for _ in range(blocks))
        self.policy = nn.Linear(width, self.cells)
        self.value = nn.Linear(width, n)

    def forward(self, x):
        h = F.relu(self.inp(x))
        for b in self.blocks:
            h = F.relu(h + b(h))
        return self.policy(h), torch.tanh(self.value(h))  # valor[0] = de quem joga


@torch.no_grad()
def evaluate(net, game):
    logits, value = net(torch.from_numpy(encode(game)).unsqueeze(0))
    moves = game.legal_moves()
    p = torch.softmax(logits[0][moves], dim=0).numpy()
    me = game.player
    absolute = [0.0] * game.n  # reordena do relativo para o absoluto
    for k in range(game.n):
        absolute[(me + k) % game.n] = float(value[0][k])
    return dict(zip(moves, p)), absolute


class Node:
    __slots__ = ("prior", "N", "W", "kids", "player")

    def __init__(self, prior, n):
        self.prior, self.N, self.W, self.kids, self.player = prior, 0, [0.0] * n, {}, None


def terminal_vector(game):
    if game.winner is not None:
        return [1.0 if p == game.winner else -1.0 for p in range(game.n)]
    return [0.0] * game.n


def search(net, game, sims, c_puct=1.5, noise=0.0):
    """PUCT multijogador. Devolve as visitas por jogada na raiz."""
    n = game.n
    root = Node(1.0, n)
    root.player = game.player
    priors, _ = evaluate(net, game)
    if noise:
        d = np.random.dirichlet([0.5] * len(priors))
        priors = {m: (1 - noise) * p + noise * x for (m, p), x in zip(priors.items(), d)}
    for m, p in priors.items():
        root.kids[m] = Node(p, n)
    for _ in range(sims):
        node, path, played = root, [root], 0
        while node.kids and not game.is_over():
            p, sq = node.player, math.sqrt(node.N + 1)
            m = max(node.kids, key=lambda k: (node.kids[k].W[p] / node.kids[k].N if node.kids[k].N else 0.0)
                    + c_puct * node.kids[k].prior * sq / (1 + node.kids[k].N))
            game.play(m)
            played += 1
            node = node.kids[m]
            node.player = game.player
            path.append(node)
        if game.is_over():
            value = terminal_vector(game)
        else:
            priors, value = evaluate(net, game)
            for m, p in priors.items():
                node.kids[m] = Node(p, n)
        for _ in range(played):
            game.undo()
        for nd in path:
            nd.N += 1
            for p in range(n):
                nd.W[p] += value[p]
    return {m: k.N for m, k in root.kids.items()}


def self_play_game(net, n, sims, temp_moves=6):
    game, records = Gamma(n), []
    while not game.is_over():
        visits = search(net, game, sims, noise=0.25)
        moves, counts = zip(*visits.items())
        pi = np.zeros(game.size, dtype=np.float32)
        total = sum(counts)
        for m, c in visits.items():
            pi[m] = c / total
        records.append((encode(game), pi, game.player))
        if len(game.history) < temp_moves:
            move = random.choices(moves, weights=counts)[0]
        else:
            move = moves[int(np.argmax(counts))]
        game.play(move)
    z = terminal_vector(game)
    data = []
    for x, pi, me in records:  # alvo do valor: resultado reordenado para quem jogava
        data.append((x, pi, np.array([z[(me + k) % n] for k in range(n)], dtype=np.float32)))
    return data, game.winner


LEAGUE = {"maxn": lambda: MaxN(2), "paranoid": lambda: Paranoid(3),
          "brs": lambda: BestReply(3), "mcts": lambda: MCTS(300)}


def league_game(net, n, sims, opponents, random_plies=2, temp_moves=6):
    """Variante: a rede aprende jogando contra baselines em vez de contra si mesma.

    So as jogadas da rede viram exemplos de treino (o alvo da politica e a busca dela).
    Os primeiros lances sao sorteados para as partidas nao se repetirem.
    """
    seat = random.randrange(n)
    others = {p: LEAGUE[random.choice(opponents)]() for p in range(n) if p != seat}
    game, records = Gamma(n), []
    for _ in range(random_plies):
        game.play(random.choice(game.legal_moves()))
    while not game.is_over():
        if game.player == seat:
            visits = search(net, game, sims, noise=0.25)
            moves, counts = zip(*visits.items())
            pi = np.zeros(game.size, dtype=np.float32)
            for m, c in visits.items():
                pi[m] = c / sum(counts)
            records.append((encode(game), pi))
            if len(game.history) < temp_moves:
                move = random.choices(moves, weights=counts)[0]
            else:
                move = moves[int(np.argmax(counts))]
        else:
            move = others[game.player].choose(game)
        game.play(move)
    z = terminal_vector(game)
    target = np.array([z[(seat + k) % n] for k in range(n)], dtype=np.float32)
    return [(x, pi, target) for x, pi in records], game.winner == seat


def train_step(net, opt, buffer, syms, n, batch=128, steps=200):
    net.train()
    total = 0.0
    for _ in range(steps):
        sample = random.sample(buffer, min(batch, len(buffer)))
        xs, pis, zs = [], [], []
        for x, pi, z in sample:
            if syms:  # uma simetria aleatoria por exemplo
                x, pi = augment(x, pi, random.choice(syms), n)
            xs.append(x), pis.append(pi), zs.append(z)
        x, pi, z = (torch.from_numpy(np.stack(a)) for a in (xs, pis, zs))
        logits, v = net(x)
        loss = F.mse_loss(v, z) - (pi * F.log_softmax(logits, dim=1)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
    net.eval()
    return total / steps


class AZAgent:
    """Joga com a rede + busca, sem ruido e sem sorteio. Compativel com tournament.py."""

    def __init__(self, net, sims=50, name="alphazero"):
        self.net, self.sims, self.name = net, sims, name

    def choose(self, game):
        visits = search(self.net, game, self.sims)
        return max(visits, key=visits.get)


def load(path, n):
    net = Net(n)
    state = torch.load(path, weights_only=False)
    net.load_state_dict(state["net"])
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--iterations", type=int, default=30)
    ap.add_argument("--games", type=int, default=20, help="partidas de self-play por iteracao")
    ap.add_argument("--sims", type=int, default=60)
    ap.add_argument("--buffer", type=int, default=20000)
    ap.add_argument("--out", default="az.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=200, help="passos de treino por iteracao")
    ap.add_argument("--save-every", type=int, default=25, help="salva copia da rede a cada k iteracoes")
    ap.add_argument("--league", type=float, default=0.0,
                    help="fracao das partidas de treino jogadas contra baselines (0 = self-play puro)")
    ap.add_argument("--league-opponents", default="maxn,paranoid",
                    help="baselines usados no treino (separados por virgula); deixe brs e mcts de fora para teste")
    ap.add_argument("--no-symmetry", action="store_true", help="desliga o aumento de dados por simetria")
    a = ap.parse_args()
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)

    syms = [] if a.no_symmetry else symmetries(a.n)
    net = Net(a.n).eval()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    buffer, start = deque(maxlen=a.buffer), 0
    if os.path.exists(a.out):  # retomada
        s = torch.load(a.out, weights_only=False)
        net.load_state_dict(s["net"]), opt.load_state_dict(s["opt"])
        buffer.extend(s["buffer"])
        start = s["iteration"]
        print(f"retomando da iteracao {start}")

    for it in range(start, a.iterations):
        t = time.time()
        outcomes = {"draw": 0, "first": 0, "other": 0}
        league_wins = league_total = 0
        for _ in range(a.games):
            if random.random() < a.league:
                data, won = league_game(net, a.n, a.sims, a.league_opponents.split(","))
                league_wins += won
                league_total += 1
                buffer.extend(data)
                continue
            data, winner = self_play_game(net, a.n, a.sims)
            buffer.extend(data)
            outcomes["draw" if winner is None else "first" if winner == 0 else "other"] += 1
        if league_total:
            outcomes["liga"] = f"{league_wins}/{league_total}"
        loss = train_step(net, opt, buffer, syms, a.n, steps=a.steps)
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "buffer": list(buffer),
                    "iteration": it + 1, "n": a.n}, a.out)
        if (it + 1) % a.save_every == 0:  # copia leve (so a rede) para avaliar depois
            torch.save({"net": net.state_dict(), "iteration": it + 1, "n": a.n},
                       a.out.replace(".pt", f"_it{it + 1}.pt"))
        print(f"iter {it + 1}/{a.iterations}  loss {loss:.3f}  self-play {outcomes}  "
              f"({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
