[English](README.md) | [简体中文](README.zh-CN.md)

# DNA Methylation Bayesian Structure Learning

This ongoing research asks whether the local dependence structure inferred from three adjacent CpG sites remains stable when the genomic window moves forward by one site. The question matters because a local model is useful only if its structure is not entirely determined by one arbitrary window boundary. Under the supervision of Prof. Pearson Antony, I built the analysis pipeline combining exhaustive three-node DAG scoring, adjacent-window compatibility analysis, and methylation-state transition modeling.

![Project presentation cover showing DNA methylation, Bayesian networks, and stochastic dynamics](figures/project-presentation-cover.jpg)

## Results at a glance

| Analysis quantity | Result |
|---|---:|
| ENCODE datasets | 121 |
| Input CpG triplets | 650,152 |
| Triplets retained after variability checks | 634,824 (97.64%) |
| Three-node DAGs scored per triplet | 25 |
| Triplet-structure score combinations | approximately 15.87 million |
| Comparable adjacent-window pairs | 461,271 |
| Pair-weighted agreement, BDeu | 89.35% |
| Pair-weighted agreement, BIC / AIC | 87.65% / 85.26% |
| Equal-weight dataset mean, BDeu | 87.60% |

![Pair-weighted structural agreement across scoring methods](figures/weighted_compatibility.png)

Pair weighting answers how often two comparable windows agree across all observed pairs; the equal-weight dataset mean gives every dataset the same influence. Both are reported because dataset sizes vary substantially. **Under either weighting scheme, BDeu produced the most consistent adjacent-window structures.**

![Valid triplets and comparable adjacent-window pairs](figures/valid_triplets_vs_comparable_pairs.png)

The second figure makes the analysis denominator explicit: a pair is comparable only when two retained triplets are consecutive and lie on the same chromosome. This produced **461,271 comparable adjacent-window pairs** after accounting for triplet-index gaps and chromosome boundaries.

## What I implemented

- Vectorized ingestion and quality control for ENCODE methylation triplet files.
- Exhaustive scoring of all 25 three-node DAGs with BIC, AIC, and BDeu.
- Alignment of overlapping triplets and comparison of the shared two-node structure.
- Dataset-level and pair-weighted summaries with diagnostics for skipped observations.
- A symbolic one-triplet expansion of a methylation-class birth–death model to eight ordered states, with its stationary joint distribution derived under a position-exchangeability assumption.
- A separate empirical two-state transition summary for adjacent CpG positions within observed triplets.
- Reproducible result tables and publication-ready figures.

## Two distinct Markov analyses

The project uses two Markov formulations for different purposes. Keeping them separate avoids treating an empirical local summary as though it were the fitted version of the theoretical eight-state model.

### Empirical local two-state summary

For a binary CpG triplet $X=(X_1,X_2,X_3)\in\{0,1\}^3$, the data contain eight ordered configurations. To summarize local adjacency, I used the observed count $n_{abc}$ of each configuration and counted the two within-triplet transitions, $X_1\rightarrow X_2$ and $X_2\rightarrow X_3$:

```math
C_{uv}=\sum_{a,b,c}n_{abc}\left[\mathbf{1}\{a=u,b=v\}+\mathbf{1}\{b=u,c=v\}\right].
```

Row normalization gives the empirical local transition matrix $\widehat P_{uv}=C_{uv}/\sum_v C_{uv}$. Across all input triplets:

| From state | To 0 | To 1 |
|---|---:|---:|
| 0 | 0.3858 | 0.6142 |
| 1 | 0.1631 | 0.8369 |

Solving $\pi=\pi\widehat P$ with $\pi_0+\pi_1=1$ gives $\pi=(0.2098,\ 0.7902)$. Because both cross-state probabilities are positive, this fitted two-state chain is irreducible; positive self-transition probabilities also make it aperiodic, so the stationary distribution is unique.

![Empirical local Markov transition matrix](figures/empirical_markov_transition_matrix.png)

**The main descriptive result is strong local persistence in the methylated state: $P(1\rightarrow1)=0.8369$, with stationary methylated-state probability $\pi_1=0.7902$.** This is a local empirical summary constructed from adjacent positions inside observed triplets—not evidence that the complete genomic CpG sequence is a stationary first-order Markov chain, and not a genome-wide causal estimate.

### Symbolic one-triplet eight-state extension

The theoretical analysis follows one fixed triplet from time $t$ to $t+1$. It starts from four methylation-count classes:

| Class | Ordered states |
|---|---|
| $MC_0$ | $000$ |
| $MC_1$ | $001,010,100$ |
| $MC_2$ | $011,101,110$ |
| $MC_3$ | $111$ |

The class-level model permits one methylation gain, one loss, or no class change in a single step. Under a position-exchangeability assumption, each class-level gain or loss probability is divided equally among the eligible CpG positions. This produces a symbolic $8\times8$ transition matrix for the same triplet, rather than a sliding-window transition such as $abc\rightarrow bc0$ or $abc\rightarrow bc1$.

If $(q_0,q_1,q_2,q_3)$ is the stationary distribution over methylation classes, the eight-state stationary distribution is

```math
\pi_{000}=q_0,\qquad
\pi_{001}=\pi_{010}=\pi_{100}=\frac{q_1}{3},
```

```math
\pi_{011}=\pi_{101}=\pi_{110}=\frac{q_2}{3},\qquad
\pi_{111}=q_3.
```

This is a symbolic theoretical result, not an eight-state numerical fit to the ENCODE data. The [full derivation](docs/one-triplet-symbolic-markov-derivation.md) gives the assumptions, the complete transition matrix, the birth–death stationary ratios, and the Bayesian-network implication.

## What the results mean

The agreement analysis supports a narrow but useful conclusion: **adjacent windows that share CpG sites usually preserve a compatible local dependence pattern, and BDeu is the most stable of the three scoring criteria in this dataset collection.** The separate theoretical extension shows why this stability should not be over-interpreted. Under the stated position-exchangeability assumption, exchangeability does not imply CpG independence. Without additional parameter restrictions, the stationary joint distribution generally has no conditional independences. For generic positive parameters, a faithful three-node Bayesian network is therefore complete; methylation-class dynamics alone cannot identify a unique sparse graph or a causal direction.

![Dataset-level BIC and BDeu compatibility](figures/bic_bdeu_scatter.png)

Each point represents one ENCODE dataset. The diagonal reference line shows that BDeu agreement is higher than BIC agreement for many datasets, while also making cross-dataset heterogeneity visible.

## Repository guide

- [Detailed analysis summary](docs/analysis_summary.md)
- [Symbolic one-triplet eight-state derivation](docs/one-triplet-symbolic-markov-derivation.md)
- [Dataset-level compatibility results](results/dataset_compatibility_summary.csv)
- [Method summary statistics](results/method_summary_statistics.csv)
- [Pair-weighted compatibility table](results/weighted_average_compatibility.csv)
- [Additional diagnostic figures](figures/)

| Path | Contents |
|---|---|
| `scripts/` | Reproducible analysis code for DAG scoring, diagnostics, transition modeling, and visualization |
| `figures/` | Selected aggregate figures generated from reviewed result tables |
| `results/` | Compact CSV tables used in the README and analysis summary |
| `docs/` | Method definitions, metric interpretation, and analysis notes |
| `data/` | Input schema and data notes |

The analysis entry points use purpose-based filenames: `analyze_all_datasets.py` runs the cross-dataset DAG analysis, `analyze_methylation_state_transitions.py` summarizes the eight observed configurations and estimates the empirical two-state local transition matrix, and `summarize_compatibility_and_pair_availability.py` produces weighted compatibility and denominator diagnostics. The symbolic one-triplet extension is documented separately because it is a theoretical derivation rather than an empirical fit.

## Reproduce the analysis

```bash
python -m pip install -r requirements.txt
python scripts/analyze_all_datasets.py --help
python scripts/analyze_methylation_state_transitions.py --help
```

The source accessions originated from ENCODE, while the data owner currently keeps the complete processed research package confidential. The public repository provides the input schema, analysis code, and aggregate outputs. For a local run with appropriately formatted files, place the `ENCFF*.tsv` files in one directory and run `python scripts/analyze_methylation_state_transitions.py --input-dir /path/to/encode-triplets`.

## My role

Main researcher. I designed and implemented the processing, DAG-scoring, adjacent-structure comparison, transition analysis, diagnostics, and visualization workflow under faculty supervision.

## Project status

The repository contains the reviewed analysis code and compact aggregate results for the current research stage. Large ENCODE inputs and unpublished collaborator materials remain outside the public repository.

