# Nonogram Solver

Solves nonogram (picture logic) puzzles for the make.fun bounty
`nonogram-solver-01-run-20261202` — "Build the best nonogram solver,
2 December 2026".

## Usage

```sh
node main.ts
```

Reads every puzzle from `$MAKEFUN_INPUT_DIR/<id>/puzzle.txt` (default
`/input`) and writes `$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (default
`/output`) — one line per row, `#` filled, `.` empty, each line exactly
as wide as the puzzle. Pure TypeScript, no dependencies, no network,
no clock reads: the same input always produces byte-identical output.

## Algorithm

1. **Line solving.** Each row/column is solved by an exact dynamic
   program over its clue's block placements, intersected with the
   cells already known. A global propagation loop repeats this until
   no line changes.
2. **Probing.** For a stuck line, try each unknown cell both ways;
   a value that makes the line impossible is fixed to the other
   value. This is exact deduction, not guessing.
3. **Belief propagation.** For large puzzles, loopy belief
   propagation in log-odds over the line-placement factors gives a
   probability for every cell. (A line's message excludes the target
   cell's own incoming weight, and the log-sum-exp uses a fast path
   when one term dominates.)
4. **Guided search.** Depth-first search branching on the most
   confident unknown cell first, believed value first, with
   propagation at every node. Attempts, in order:
   - small puzzles (≤ 1200 cells): probing + plain search;
   - medium puzzles (≤ 2600 cells): BP(60) search, then probing +
     plain search, then BP(25) search with a large node budget;
   - large puzzles: BP(60) search, then BP(25) search with a large
     node budget, then a conflict-jumping search.
5. **Work budgets, not wall-clock cutoffs.** Every attempt is capped
   by a deterministic count of line solves and search nodes, and the
   whole set shares one budget with a reserve kept for the puzzles
   still to come — so a pathological set can never time out (a timed
   out run scores 0), and the two grading runs agree byte for byte.

## Test results

Local machine, Node v24.22.1 (the grader uses Node 22.23.4; the solver
uses only erasable TypeScript and plain Node APIs, so it runs the same
on both).

| Set | Solved | Time |
| --- | --- | --- |
| Practice (kit, 10 puzzles) | **10/10** | 13.7 s (grade-local, two runs: 13.7 s / 13.5 s) |
| Random set 1 (kit generator) | 8/10 | 19.9 s |
| Random set 2 (kit generator) | 8/10 | 30.4 s |

`makefun grade-local --kit . --bot <repo> --driver process` on the
practice set: **score 1,000,000** (every instance 1000/1000),
**answered 10/10**, L1 regrade reproduced byte for byte. The house
baseline (line-guess 1.0.0) scores 200,000 on the same set.

The two unsolved puzzles in each random set are hard instances that
resist every attempt in the ladder (they burn their full work budget
and still fail); the set budget guarantees the rest of the set is
still answered instead of the run timing out.

## Files

- `main.ts` — the whole solver
- `README.md` — this file
- `LICENSE` — MIT
