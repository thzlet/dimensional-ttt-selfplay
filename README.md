# Dimensional Tic-Tac-Toe

Code for the paper **"Dimensional Tic-Tac-Toe with n Players: Formalization and Validation via Reinforcement Learning Self-Play"** (Kilbert Amorim Maciel and Letícia Rosemberg Sousa, IFCE).

## The game

Γₙ is Tic-Tac-Toe played by **n players** on the **3ⁿ board** (n = 2 is the classic 3 × 3 game, n = 3 is 3 × 3 × 3 with three players). Players take turns in order, and whoever completes a line of three cells first wins. The board has (5ⁿ − 3ⁿ)/2 winning lines (8 for n = 2, 49 for n = 3). If the board fills with no line, the game is a draw.

## Research questions

- **PP1, combinatorics:** exact line counts, balanced line-free colorings (draws) for each n, and the minimum number of colors without a monochromatic line.
- **PP2, strategy:** can player 1 force a win, or at least a draw, in Γ₃?
- **PP3, self-play:** can multiplayer AlphaZero recover and extend these results? Evaluated for n = 3 against four search baselines.

## Repository layout

```
src/
├── gamma.py       game engine (board, winning lines, moves, undo)
├── pp1.py         PP1: counts, balanced draws and chromatic numbers (SAT)
├── pp2.py         PP2: Maker–Breaker relaxation and exact paranoid search on Γ₃
├── agents.py      PP3 baselines: random, maxⁿ, paranoid, Best-Reply Search, MCTS
├── tournament.py  small round-robin among the baselines
├── pairs.py       baselines against each other (one against two copies), 600 games per pair
├── az.py          PP3: multiplayer AlphaZero (self-play, optional league training)
└── eval_az.py     PP3: evaluation of trained agents against the baselines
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
torch    # only needed for PP3
```

## Usage

Run from inside `src/`.

```bash
python pp1.py   # a few minutes; writes resultados_pp1.json
python pp2.py   # a few minutes; writes resultados_pp2.json
```

**PP3.** Baselines against each other (about 15 minutes on two cores):

```bash
python pairs.py --games 200 --out pairs.json
```

Training the AlphaZero agent (about 30 minutes on a Colab CPU; use `--league 0` for pure self-play):

```bash
python az.py --n 3 --iterations 100 --games 40 --sims 100 --steps 200 \
    --league 0.5 --league-opponents maxn,paranoid --save-every 100 --seed 0 --out az_v3.pt
```

Evaluating a trained agent against each of the four baselines, with four random opening plies and 600 games per baseline:

```bash
python eval_az.py --n 3 --models az_v3_it100.pt --games 200 --sims 100 --random-plies 4
```

Everything works on Google Colab (clone the repository, `cd` into `src/`, then `!pip install python-sat numpy torch`). Trained checkpoints (`*.pt`) and result files are not versioned.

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

**PP3** (Γ₃, 600 distinct games per pairing, one lone player against two identical copies of the opponent, 95% Wilson intervals):

- Baselines against each other do not form a ranking: two copies of maxⁿ beat every other baseline, while Best-Reply Search is the strongest against paranoid. For this reason 33.3% is not a useful reference, and agents are compared against the same opponents.
- League-trained AlphaZero (half of the games against maxⁿ and paranoid; two seeds) wins 43–46% against two MCTS, 22–23% against two maxⁿ, 25–27% against two paranoid and 22–25% against two BRS, in the range of the baselines and clearly above them against maxⁿ.
- Pure self-play with the same settings gives 45%, 16%, 26% and 23% respectively. League training helped clearly only against maxⁿ.
- One run per seed, small network, n = 3 only. Differences of a few points between runs should not be interpreted.

Full numbers are in the paper.

## How the results are checked

- Line counts are compared against the closed formula, and the number of lines through each cell against its closed form.
- Every coloring found by the SAT solver is re-verified independently.
- The paranoid search with shortcuts is tested against the search without shortcuts on random positions, and against known values (3 × 3 is a draw, 3 × 3 × 3 is a first-player win).
- The 48 board symmetries used for caching are checked to preserve the set of lines.
- In the evaluations, the first four plies are random and every game is checked to be distinct, because deterministic agents otherwise repeat the same game.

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
