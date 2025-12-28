# Condorcet Ranking Routines for GPU in PyTorch

Efficient, batch-parallelized PyTorch implementations of Condorcet voting algorithms designed for high-performance GPU execution.

<center>
<img src="./election_triangle.png" width="400">
</center>

## Condorcet Methods

A **Condorcet Method** is any election system that guarantees to elect the "Condorcet Winner"—a candidate who beats every other candidate in a head-to-head pairwise vote. While all Condorcet methods agree when a perfect hierarchy exists, they differ in how they resolve preference **cycles** (e.g., A > B > C > A) and **ties** (e.g., A = B).

* **Kemeny-Young:** Ranks candidates to maximize the total number of voter preferences honored (or minimize the number of voter preferences ignored). It is the maximum likelihood estimator for the "correct" ranking but is NP-Hard to solve exactly for large $K$.
* **Copeland:** Ranks candidates by their total number of pairwise victories (wins minus losses). It is fast ($O(K^2)$) but margin-blind; it often produces ties in cyclic graphs.
* **Schulze:** Ranks candidates based on the strength of the strongest path of victories between them. It resolves cycles by dropping the weakest link in the cycle.
* **Ranked Pairs (Tideman):** Constructs a ranking by locking in pairwise majorities from strongest to weakest, skipping any that would create a cycle. It prioritizes the largest majorities above all else.

Kemeny-Young is often considered the "gold standard" among Condorcet methods. While it is NP-Hard to compute exactly in specially constructed cases, good interative methods almost always converges to what is putatively a global optimum, in the sense that no better solution is found in many retries from random or tailored starting orders.

In realistic cases, the global optimum is usually found with certainty because a global hierarchy exists, easily found and verified by (e.g.) Copeland. So, iteration for Kemeny-Young is needed only in the rare (or specially constructed) other cases.

## Preference Matrix

The core input for all routines is a matrix (in PyTorch, a tensor) representing pairwise voter preferences.

* **Shape:** `(K, K)` where K is the number of candidates to be ranked.
* **Definition:** The entry `T[i, j]` contains the number of voters who prefer candidate $i$ over candidate $j$. A voter's tie between $i$ and $j$ affects neither the $[i,j]$ nor $[j,i]$ entry.

## Initializations for Iterative Approximations

When Copeland (or any other Condorcet method) identifies ties or cycles, its ranking is nevertheless useful as an initial guess for Kemeny-Young. Similarly, Schulze and Ranked Pairs can provide initial guesses.

**Borda Count** assigns points to candidates based on their average rank position.
It is **not** a Condorcet method, as it can fail to elect a candidate who wins all head-to-head matchups. However, Borda is computationally instant ($O(K)$ given a preference matrix) and provides a statistically strong approximation of the global consensus. This makes it the ideal **initialization algorithm** for seeding the heavier Kemeny-Young heuristic solver.

**Random** initial guesses are useful for increasing confidence that an optimum score found repeatedly by other methods is globally the best.

So there are five initialization strategies: Copeland, Schulze, Ranked Pairs, Borda, and Random.

## Iteration Strategy

Batches of ranking initializations (permuations of candidates) for each of the above initialization strategies are initialized. Each initialization within the batch is subsequently evolved independently of all the others via GPU parallelism.

The iteration outer loop consists of settable number of insertion steps, followed by one windowed optimization. The outer loop is exited when any of these occur: (i) max iterations exceeded, (ii) all initialization strategies have saturated at a non-improving number of instances with scores equal to the global best across all strategies, or (iii) more than half of the instances of every iteration strategy agree with the single global best score.

* **`insertion_step`**: Optimizes rankings by sequentially removing and re-inserting every candidate at its score-maximizing position. Effective at overall approximate candidate positioning.
* **`window_optimization_step`**: Refines rankings by brute-forcing the optimal order within a small sliding window of candidates. Effective at refining candidate positions and breaking cycles.
* **`full_heuristic_solver`**: Orchestrates the full Kemeny-Young heuristic pipeline (initialization, insertion moves, and window optimization loops) to find the optimal ranking.

Although the Copeland, Schulze, Ranked Pairs, Borda batches start with their own single best permutation in in each group, the subsequent evolution of each copy is randomized by different random orders in their insertion steps. The Random batch starts with individual random permuations.

## Other Routines Used for Ranking

* **`get_batch_of_permutations`**: Generates a batch of random candidate permutations using GPU-efficient sorting.
* **`kemeny_scores`**: Computes the Kemeny-Young score for a batch of full or partial candidate permutations.
* **`get_copeland_ranking`**: Computes the Copeland ranking, resolving ties by averaging their ranks (returned). Also returning flags indicating if the result is tie-free and cycle-free (perfectly transitive), thus indicating whether Kemeny-Young is needed to resolve.
* **`get_schulze_ranking`**: Computes the Schulze ranking using a vectorized Floyd-Warshall path solver.
* **`get_ranked_pairs_ranking`**: Computes the Ranked Pairs (Tideman) ranking. The algorithm does not parallelize well, so this is a sequential NumPy implementation. It is fast for <30 candidates.
* **`get_borda_ranking`**: Calculates the Borda Count ranking to use as a fast initialization.

## Helper Routines for Analysis and Testing

* **`merit_percent`**: Calculates the percentage of total pairwise voter preferences that are satisfied by a given ranking (the Kemeny Index).
* **`substitute_other_cands_to_first_place`**: Computes a diagnostic vector of scores by forcing each candidate in turn to the 1st rank position while preserving the relative order of the others. Should be monotonically decreasing.
* **`extract_best_permutations`**: Identifies and returns the unique rankings that achieve the highest Kemeny score within the current batch.
* **`generate_impartial_culture`**: Generates synthetic preference data using the "Impartial Culture" model (uniform random rankings), which, especially for small numbers of voters, maximizes the probability of generating ties and difficult Condorcet cycles.
* **`generate_spatial_kemeny_data`**: Generates realistic synthetic preference data using a Spatial Model, where voters rank candidates based on Euclidean distance within a latent Dirichlet factor space.
* **`force_cycle_and_ties`**: Manually injects pathological cases (a 3-cycle and a perfect tie) into an existing preference tensor for testing.
* **`plot_dirichlet_triangle`**: Visualizes the generative Dirichlet distributions for voters and candidates as contour plots on a 2D ternary triangle. See plot at top above for an example.

## Input/Output Routines

* **`read_preference_file`** reads a text file with lines, each from one voter, in the format<br>
  Bob > Alice = Joe = Fred > Susan > 778 > Whoever<br>
  outputting a preference matrix and a list of candidates found. Whitespace and upper/lower case is not significant; otherwise the candidate names can be any strings. Only > and = are allowed (not <).

* **`generate_impartial_culture`** (above) has an option to output its generated voters in the above format, for testing the input routine.

## Typical Performance

With $\lesssim 30$ candidates, runs in a few seconds on a consumer-grade GPU, with batch sizes (number of optimization starting points) of several thousand. Rarely takes more than a few outer-loop iterations before converging.

## Installation

A single Jupyter .ipynb file is provided. Execute the cells one at a time in order as you understand the code.
