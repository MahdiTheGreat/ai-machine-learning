# Game-Playing Systems & MCTS

Adversarial search and decision-making agents for Tic-Tac-Toe and generalized board games.

## Implementations
- **Monte Carlo Tree Search (MCTS):**
  - Built MCTS agents for Tic-Tac-Toe with custom rollouts and scalability across varying board dimensions.
  - Implements the 4 classic MCTS phases: Selection (Upper Confidence Bound for Trees / UCB1 with configurable exploration parameter), Expansion, Simulation (with custom heuristic threat-blocking rollouts), and Backpropagation.
- **Heuristic Adversarial Strategies:**
  - Implemented fork creation detection, fork blocking, winning move lookaheads, and strategic positional prioritization in `TicTacToe_Heuristics.ipynb`.
