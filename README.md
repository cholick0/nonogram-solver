[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/cholick0/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/cholick0/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram solver

Entry for the make.fun bounty "Build the best nonogram solver, 2 December 2026".

One Node 22 program (`main.ts`) answers all 10 instances of a set. It combines
exact line solving (forward/backward DP over a per-clue automaton) with
belief-propagation-guided decimation for loose puzzles and a
conflict-directed backjumping search (with line-placement decisions and
probing) for the endgame. Search is budgeted by counted work units rather
than the clock, so two executions write identical bytes.

Run locally against the kit practice set:

    mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
