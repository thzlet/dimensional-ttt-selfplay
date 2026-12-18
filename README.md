# Dimensional Tic-Tac-Toe

Code for the paper **"Dimensional Tic-Tac-Toe with n Players: Formalization and Validation via Reinforcement Learning Self-Play"** (Kilbert Amorim Maciel and Letícia Rosemberg Sousa, IFCE).

## The game

Γₙ is Tic-Tac-Toe played by **n players** on the **3ⁿ board** (n = 2 is the classic 3 × 3 game, n = 3 is 3 × 3 × 3 with three players). Players take turns in order, and whoever completes a line of three cells first wins. The board has (5ⁿ − 3ⁿ)/2 winning lines (8 for n = 2, 49 for n = 3). If the board fills with no line, the game is a draw.

## Research questions

- **PP1, combinatorics:** exact line counts, balanced line-free colorings (draws) for each n, and the minimum number of colors without a monochromatic line.
- **PP2, strategy:** can player 1 force a win, or at least a draw, in Γ₃?
- **PP3, self-play:** can multiplayer AlphaZero recover and extend these results? *(in progress: AlphaZero implemented, full training runs pending)*

## Repository layout

```
src/
├── gamma.py        game engine (board, winning lines, moves, undo)
├── pp1.py          PP1: counts, balanced draws and chromatic numbers (SAT)
├── pp2.py          PP2: Maker–Breaker relaxation and exact paranoid search on Γ₃
├── agents.py       PP3 baselines: random, MCTS, maxⁿ, paranoid, Best-Reply Search
├── az.py           PP3: multiplayer AlphaZero (self-play training, resumable)
├── eval_az.py      PP3: evaluates a trained AlphaZero against the baselines
└── tournament.py   PP3: round-robin between agents, rotating every seat
```

## Installation

Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

`requirements.txt`:

```
python-sat
numpy
torch    # only needed for the AlphaZero part of PP3
```

## Usage

Run from inside `src/`.

```bash
python pp1.py          # a few minutes; writes resultados_pp1.json
python pp2.py          # a few minutes; writes resultados_pp2.json
python tournament.py   # about 20 seconds
python az.py --n 3 --iterations 100 --games 40 --sims 100 --out az_n3.pt
python eval_az.py --n 3 --model az_n3.pt --games 10
```

All of them work on Google Colab (upload the files, then `!pip install python-sat` and `!python pp1.py`).

## Results so far

**PP1** (checked up to n = 6):

- Line counts 8, 49, 272, 1441 and 7448 for n = 2 to 6, matching (5ⁿ − 3ⁿ)/2.
- A balanced line-free coloring exists for every n from 2 to 6. Each one is verified by replaying it as a full game with no winner.
- The minimum number of colors without a monochromatic line is 2 for dimensions 1 and 2, and 3 for dimensions 3 to 6.

These are computational results for the listed n only, not a proof for all n.

**PP2** (Γ₃):

- The Maker–Breaker relaxation M₃(1:2) is won by Maker in 5 moves, so it does not settle the real game.
- With the other two players acting as a coalition, player 1 can force **neither a win nor a draw**.
- An independent checker replays all of player 1's moves against the coalition's replies (about 2 million positions) to confirm it.

The coalition assumption matters: the result says nothing about play where each player acts alone.

**PP3 baselines** (Γ₃, preliminary):

- Each baseline beats two random players in 97% to 100% of 30 games.
- In a round-robin of MCTS, maxⁿ, paranoid and Best-Reply Search (36 games each), win rates were 39%, 22%, 33% and 39%, with no draws. With so few games, these differences are not conclusive.
- Search depths and the number of MCTS simulations are provisional.

## How the results are checked

- Line counts are compared against the closed formula, and the number of lines through each cell against its closed form.
- Every coloring found by the SAT solver is re-verified independently.
- The paranoid search with shortcuts is tested against the search without shortcuts on random positions, and against known values (3 × 3 is a draw, 3 × 3 × 3 is a first-player win).
- The 48 board symmetries used for caching are checked to preserve the set of lines.
- Each baseline agent is sanity-checked against random opponents.

## Citation

```bibtex
@misc{maciel2027dimensional,
  author = {Maciel, Kilbert Amorim and Sousa, Let{\'i}cia Rosemberg},
  title  = {Dimensional Tic-Tac-Toe with n Players: Formalization and Validation via Reinforcement Learning Self-Play},
  year   = {2027}
}
```

## License

MIT. See `LICENSE`.
