# Symbolic one-triplet Markov derivation

This note documents the theoretical part of the project separately from the empirical transition summary. The two analyses answer different questions and should not be interpreted as the same fitted model.

## 1. State space and methylation classes

For one fixed CpG triplet at time $t$, write

```math
X_t=(X_{1t},X_{2t},X_{3t})\in\{0,1\}^3,
```

where 1 denotes a methylated site. The eight ordered configurations are grouped by the number of methylated sites:

| Methylation class | Ordered triplet states |
|---|---|
| $MC_0$ | $000$ |
| $MC_1$ | $001,010,100$ |
| $MC_2$ | $011,101,110$ |
| $MC_3$ | $111$ |

The model follows the birth-death structure used for methylation classes in Affinito et al.: during one transition, the triplet can gain one methyl group, lose one methyl group, or remain in the same class. It does not permit a one-step change of two or three sites.

This is a transition of the **same fixed triplet from $t$ to $t+1$**. It is not the sliding-window transition $(X_n,X_{n+1},X_{n+2})\rightarrow(X_{n+1},X_{n+2},X_{n+3})$.

## 2. Class-level dynamics

Let

- $\lambda_k$ be the probability of moving from $MC_k$ to $MC_{k+1}$,
- $\mu_k$ be the probability of moving from $MC_k$ to $MC_{k-1}$, and
- $s_k=1-\lambda_k-\mu_k$ be the probability of remaining in $MC_k$, with $\mu_0=0$ and $\lambda_3=0$.

The class-level transition matrix is

```math
P_{MC}=
\begin{pmatrix}
s_0 & \lambda_0 & 0 & 0\\
\mu_1 & s_1 & \lambda_1 & 0\\
0 & \mu_2 & s_2 & \lambda_2\\
0 & 0 & \mu_3 & s_3
\end{pmatrix}.
```

## 3. Eight-state expansion

To expand the class model to ordered triplet states, I add a position-exchangeability assumption: conditional on a gain or loss, the class-level transition probability is divided equally among the eligible CpG positions.

Using the state order

```math
(000,001,010,100,011,101,110,111),
```

the symbolic transition matrix is

```math
P_8=
\begin{pmatrix}
s_0 & \lambda_0/3 & \lambda_0/3 & \lambda_0/3 & 0 & 0 & 0 & 0\\
\mu_1 & s_1 & 0 & 0 & \lambda_1/2 & \lambda_1/2 & 0 & 0\\
\mu_1 & 0 & s_1 & 0 & \lambda_1/2 & 0 & \lambda_1/2 & 0\\
\mu_1 & 0 & 0 & s_1 & 0 & \lambda_1/2 & \lambda_1/2 & 0\\
0 & \mu_2/2 & \mu_2/2 & 0 & s_2 & 0 & 0 & \lambda_2\\
0 & \mu_2/2 & 0 & \mu_2/2 & 0 & s_2 & 0 & \lambda_2\\
0 & 0 & \mu_2/2 & \mu_2/2 & 0 & 0 & s_2 & \lambda_2\\
0 & 0 & 0 & 0 & \mu_3/3 & \mu_3/3 & \mu_3/3 & s_3
\end{pmatrix}.
```

For example, $000$ can remain unchanged or gain methylation at one of three positions, so each transition from $000$ to an $MC_1$ state receives probability $\lambda_0/3$. State $011$ has two methylated sites that can lose methylation, so its two transitions to $MC_1$ each receive probability $\mu_2/2$.

## 4. Stationary distribution

For positive birth and death probabilities, the class-level stationary weights satisfy the birth-death ratios

```math
r_1=\frac{\lambda_0}{\mu_1},\qquad
r_2=\frac{\lambda_0\lambda_1}{\mu_1\mu_2},\qquad
r_3=\frac{\lambda_0\lambda_1\lambda_2}{\mu_1\mu_2\mu_3},
```

with $Z=1+r_1+r_2+r_3$. Therefore

```math
q_0=\frac{1}{Z},\qquad
q_1=\frac{r_1}{Z},\qquad
q_2=\frac{r_2}{Z},\qquad
q_3=\frac{r_3}{Z}.
```

The exchangeability assumption distributes each class weight equally across its ordered states:

```math
\pi_{000}=q_0,
```

```math
\pi_{001}=\pi_{010}=\pi_{100}=\frac{q_1}{3},
```

```math
\pi_{011}=\pi_{101}=\pi_{110}=\frac{q_2}{3},
```

```math
\pi_{111}=q_3.
```

Equivalently,

```math
P(X_1=x_1,X_2=x_2,X_3=x_3)
=
\frac{q_{x_1+x_2+x_3}}{\binom{3}{x_1+x_2+x_3}}.
```

## 5. Implication for a Bayesian network

The stationary distribution is exchangeable because configurations with the same number of methylated sites receive the same probability. Exchangeability alone does not imply independence. Independence would require the additional binomial restriction

```math
q_k=\binom{3}{k}\theta^k(1-\theta)^{3-k}.
```

Without that restriction, the symbolic model generally does not imply marginal or conditional independence among the three CpG sites. For generic positive parameters, a complete three-node DAG can represent the stationary distribution faithfully. The direction of that DAG is a statistical factorization, not a biological causal direction.

## Scope

This derivation is a theoretical extension of the methylation-class model. It does not estimate numerical eight-state transition probabilities from the ENCODE files. The separate empirical analysis in the main README estimates a two-state local transition matrix from adjacent positions within observed triplets.

Reference: Affinito O. et al. (2016), *Modeling DNA methylation by analyzing the individual configurations of single molecules*, [DOI: 10.1080/15592294.2016.1246108](https://doi.org/10.1080/15592294.2016.1246108).
