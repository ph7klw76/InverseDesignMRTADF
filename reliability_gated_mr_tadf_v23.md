# Reliability-Gated Operator-Based Inverse Design of Novel MR-TADF Emitters in v23: Chemical Generation, Mathematical Scoring, and Validation Prioritization

## Abstract

The v23 MR-TADF inverse-design pipeline implements a reliability-gated, operator-based molecular proposal engine for the discovery of multi-resonance thermally activated delayed fluorescence emitters. Unlike unconstrained deep generative models, v23 does not generate molecules from an opaque latent representation. Instead, it constructs candidates by applying chemically annotated graph transformations to validated seed molecules. These transformations are controlled by scaffold family, atom-site role, edit compatibility, synthetic-accessibility constraints, neutral closed-shell requirements, applicability-domain restrictions, and duplicate rejection.

Candidate ranking is formulated as a multi-factor mathematical decision function. For each generated molecule, surrogate models predict ΔE_ST, T2–T1, T1–S1(SOC), T2–S1(SOC), oscillator strength, and singlet-energy-related targets, each with an uncertainty estimate. These predictions are converted into expected-improvement and feasibility terms under the chosen objective. The final ranking score integrates constrained expected improvement, MR structural quality, applicability-domain score, parent trust, training-distribution trust, and controlled novelty. A separate validation-priority score then balances predicted promise with novelty and reliability for external DFT, TD-DFT, or experimental follow-up.

This framework operationalizes a central principle of scientific inverse design: candidates should be novel enough to advance chemical space, reliable enough to be meaningful under the surrogate model, and physically plausible enough to justify expensive validation.

## 1. Design Principle

The v23 pipeline treats molecular discovery as a constrained optimization problem over a chemically structured design manifold. The design variable is a candidate molecule \(x\), represented as a molecular graph derived from a seed molecule \(x_0\) by a sequence of allowed edits.

The pipeline seeks candidates that maximize a reliability-gated utility function:

\[
x^\star
=
\arg\max_{x \in \mathcal{C}}
S_{\mathrm{final}}(x),
\]

where \(\mathcal{C}\) is the set of generated candidates that survive molecular validity, MR-TADF motif, synthetic-accessibility, duplicate, and applicability-domain integrity filters.

The key idea is that v23 does not optimize predicted photophysics alone. Instead, it optimizes predicted improvement subject to chemical validity, structural quality, novelty, and model reliability.

## 2. Candidate Generation as Scaffold-Aware Graph Transformation

### 2.1 Seed-centered design space

The generator starts from a set of seed molecules:

\[
\mathcal{S}
=
\{x_1, x_2, \ldots, x_n\}.
\]

For each seed \(x_i\), the pipeline detects an MR core, assigns a scaffold family, labels atom-site roles, and identifies permitted edit sites. Each seed is transformed into a site catalogue:

\[
\Gamma(x_i)
=
\left(
\mathrm{core},
\mathrm{family},
\mathrm{roles},
\mathrm{allowed\ sites},
\mathrm{allowed\ operators}
\right).
\]

The generated design space is therefore not the set of all possible molecular graphs. It is the set of molecules reachable from seed structures through chemically permitted graph edits:

\[
\mathcal{G}
=
\left\{
T_k(x_i)
:
x_i \in \mathcal{S},
\;
T_k \in \mathcal{T}_{\mathrm{allowed}}(x_i)
\right\},
\]

where \(T_k\) denotes a molecular graph transformation and \(\mathcal{T}_{\mathrm{allowed}}(x_i)\) is the set of edits allowed by the seed’s scaffold family and atom-role map.

### 2.2 Scaffold and atom-role constraints

Each atom is assigned a role such as frozen, HOMO-like, LUMO-like, overlap, perimeter, steric, node-safe, moderate, or forbidden. The permission function can be written abstractly as:

\[
A(f,r,t)
=
\begin{cases}
1, & \text{if edit type } t \text{ is allowed for scaffold family } f \text{ and atom role } r,\\
0, & \text{otherwise}.
\end{cases}
\]

An edit is attempted only if:

\[
A(f(x), r_j(x), t) = 1,
\]

where \(f(x)\) is the scaffold family of molecule \(x\), \(r_j(x)\) is the role of atom \(j\), and \(t\) is the proposed edit type.

This prevents destructive edits at frontier-sensitive positions while permitting chemically meaningful substitutions, annulations, rigidification motifs, and topology expansions at safer positions.

### 2.3 Weighted stochastic operator selection

During generation, each worker samples an operator from a weighted distribution:

\[
P(T_k) = \frac{w_k}{\sum_j w_j}.
\]

The operator set includes fluorination, methylation, aza/diaza substitution, F+aza coupled edits, tert-butyl substitution, donor grafting, cyano substitution, sulfur oxidation, benzannulation, rim-BN extension, phosphorus insertion, carbonyl-MR annulation, QAO/DiKTa extension, BON fusion, rim-BON fusion, multi-boron fusion, direct double borylation, spirofluorene fusion, spiro locks, sulfur locks, chalcogen locks, site-specific chalcogen scans, and O→S/O→Se position scans.

Each generated product is then sanitized and converted into a canonical molecular representation. If sanitization fails, the molecule is discarded.

## 3. Molecular Validity and Hard Filtering

A generated candidate \(x\) is retained only if it passes a hard-filter indicator:

\[
H(x)
=
\prod_m h_m(x),
\]

where each \(h_m(x)\in\{0,1\}\) corresponds to one chemical validity criterion.

The hard-filter criteria include:

1. allowed element set;
2. neutral closed-shell character;
3. absence of formal charge;
4. absence of radical electrons;
5. presence of an MR-defining motif;
6. presence of relevant heteroatom donor/acceptor character;
7. minimum aromatic-ring count;
8. allowed heavy-atom range;
9. rotatable-bond constraint;
10. minimum MR-core size;
11. retrosynthetic-feasibility heuristics;
12. corpus-relative synthetic-accessibility threshold;
13. non-duplication against seed and training structures.

Thus:

\[
x \in \mathcal{C}
\quad
\Longleftrightarrow
\quad
x \in \mathcal{G}
\;\;\text{and}\;\;
H(x)=1.
\]

The duplicate-rejection criterion is evaluated by molecular identity, using canonicalized molecular representations such as InChI. This prevents rediscovery of training or seed molecules before novelty scoring is even considered.

## 4. Surrogate Prediction Model

For each retained candidate \(x\), the surrogate predicts a vector of target properties:

\[
\boldsymbol{\mu}(x)
=
\left[
\mu_{\Delta E_{\mathrm{ST}}},
\mu_{T_2-T_1},
\mu_{\mathrm{SOC1}},
\mu_{\mathrm{SOC2}},
\mu_{f},
\mu_{S}
\right],
\]

with corresponding uncertainty estimates:

\[
\boldsymbol{\sigma}(x)
=
\left[
\sigma_{\Delta E_{\mathrm{ST}}},
\sigma_{T_2-T_1},
\sigma_{\mathrm{SOC1}},
\sigma_{\mathrm{SOC2}},
\sigma_{f},
\sigma_{S}
\right].
\]

The targets are:

\[
\Delta E_{\mathrm{ST}}, \quad
T_2-T_1, \quad
T_1-S_1(\mathrm{SOC}), \quad
T_2-S_1(\mathrm{SOC}), \quad
f_{\mathrm{osc}}, \quad
S.
\]

The uncertainties may be conformally rescaled, including scaffold-aware scaling when available:

\[
\sigma'_j(x)
=
\kappa_j(x)\sigma_j(x),
\]

where \(\kappa_j(x)\) is either a global or scaffold-specific calibration factor.

## 5. Feasibility Probabilities

Many ranking terms are expressed as posterior feasibility probabilities under a Gaussian predictive approximation:

\[
Y_j(x) \sim \mathcal{N}(\mu_j(x), \sigma_j^2(x)).
\]

For a target constrained to an interval \([a,b]\), the feasibility probability is:

\[
P(a \leq Y_j \leq b)
=
\Phi\left(\frac{b-\mu_j}{\sigma_j}\right)
-
\Phi\left(\frac{a-\mu_j}{\sigma_j}\right),
\]

where \(\Phi\) is the standard normal cumulative distribution function.

### 5.1 ΔE_ST regime feasibility

For the default non-inverted regime:

\[
p_{\Delta E}
=
P(0 \leq \Delta E_{\mathrm{ST}} \leq E_{\max}).
\]

For an inverted-singlet design regime:

\[
p_{\Delta E}
=
P(-E_{\max} \leq \Delta E_{\mathrm{ST}} \leq E_{\max}).
\]

### 5.2 T2–T1 feasibility

\[
p_{T_2T_1}
=
P(0 \leq T_2-T_1 \leq \tau_{T_2T_1}).
\]

### 5.3 Oscillator-strength feasibility

\[
p_f
=
P(f_{\mathrm{osc}} \geq f_{\min})
=
1
-
\Phi\left(
\frac{f_{\min}-\mu_f}{\sigma_f}
\right).
\]

### 5.4 SOC feasibility

For each SOC channel:

\[
p_{\mathrm{SOC},k}
=
P(\mathrm{SOC}_k \geq \mathrm{SOC}_{k,\min})
=
1
-
\Phi\left(
\frac{\mathrm{SOC}_{k,\min}-\mu_{\mathrm{SOC},k}}
{\sigma_{\mathrm{SOC},k}}
\right).
\]

Under the default adaptive objective, SOC is reported as a diagnostic and screening signal rather than always being included as an active ranking gate. Under the full `TADF_FoM` objective, SOC may directly enter the acquisition and feasibility score.

### 5.5 Singlet-window feasibility

The adaptive objective always applies a singlet-energy window:

\[
p_S
=
P(S_{\min} \leq S \leq S_{\max})
=
\Phi\left(\frac{S_{\max}-\mu_S}{\sigma_S}\right)
-
\Phi\left(\frac{S_{\min}-\mu_S}{\sigma_S}\right).
\]

## 6. Expected Improvement for ΔE_ST Minimization

For objectives based on minimizing \(\Delta E_{\mathrm{ST}}\), the pipeline uses a minimization expected-improvement term.

Let \(y_b\) be the robust incumbent value, \(\xi\) the exploration margin, and \(\mu_D,\sigma_D\) the predicted mean and uncertainty for \(\Delta E_{\mathrm{ST}}\). Define:

\[
\mu_D^{\mathrm{eff}}
=
\max(\mu_D, D_{\min}),
\]

where \(D_{\min}=0\) in the default non-inverted regime and may be negative under the inverted-singlet option.

The improvement is:

\[
I
=
y_b
-
\mu_D^{\mathrm{eff}}
-
\xi.
\]

Then:

\[
Z
=
\frac{I}{\sigma_D}.
\]

The expected improvement is:

\[
\mathrm{EI}_{\Delta E}
=
\max
\left[
I\Phi(Z)
+
\sigma_D\phi(Z),
0
\right],
\]

where \(\phi\) is the standard normal probability density function.

This term rewards candidates predicted to improve the current small-gap target while accounting for uncertainty.

## 7. TADF Figure of Merit

For objectives involving the TADF figure of merit, v23 evaluates a logarithmic photophysical score.

The full SOC-inclusive form is:

\[
\mathrm{FoM}_{\mathrm{TADF}}
=
\log_{10}(f_{\mathrm{osc}})
+
2\log_{10}(\mathrm{SOC}_{\mathrm{eff}})
-
2\log_{10}(\Delta E_{\mathrm{ST}}),
\]

where:

\[
\mathrm{SOC}_{\mathrm{eff}}
=
\max
\left[
T_1-S_1(\mathrm{SOC}),
T_2-S_1(\mathrm{SOC})
\right].
\]

The predictable-axis form excludes SOC:

\[
\mathrm{FoM}_{\mathrm{pred}}
=
\log_{10}(f_{\mathrm{osc}})
-
2\log_{10}(\Delta E_{\mathrm{ST}}).
\]

In practice, numerical floors are applied to prevent logarithmic divergence, and regime constraints prevent physically invalid negative-gap samples from receiving artificial reward.

For nonlinear FoM objectives, expected improvement is estimated by Monte Carlo sampling from the predictive posterior. When residual covariance is available, the posterior sampling may incorporate cross-target residual correlation.

## 8. Constrained Expected Improvement

The core acquisition term is constrained expected improvement, denoted:

\[
\mathrm{CEI}(x).
\]

Its structure depends on the objective.

### 8.1 Adaptive objective

Under the adaptive objective, \(\Delta E_{\mathrm{ST}}\) and the singlet window are always active. The T2–T1 and fOSC axes are activated only when the candidate lies in a locally reliable region.

Let:

\[
I_T(x) \in \{0,1\}
\]

indicate whether T2–T1 is active, and:

\[
I_f(x) \in \{0,1\}
\]

indicate whether fOSC is active.

Then the adaptive constrained acquisition can be written conceptually as:

\[
\mathrm{CEI}_{\mathrm{adaptive}}
=
\mathrm{EI}_{\Delta E}
\cdot
P
\left(
\Delta E_{\mathrm{ST}} \in \mathcal{R}_{\Delta E},
\;
S \in [S_{\min},S_{\max}],
\;
C_T^{I_T},
\;
C_f^{I_f}
\right),
\]

where:

\[
C_T = \{0 \leq T_2-T_1 \leq \tau_{T_2T_1}\},
\]

and:

\[
C_f = \{f_{\mathrm{osc}} \geq f_{\min}\}.
\]

If residual covariance is available, this joint feasibility can be estimated using correlated Monte Carlo sampling. Otherwise, it reduces approximately to a product of marginal probabilities.

### 8.2 Predictable-axis objective

For the `dEST_fOSC` objective:

\[
\mathrm{CEI}_{\Delta E+f}
=
\mathrm{EI}
\cdot
p_{\Delta E}
\cdot
p_{T_2T_1}
\cdot
p_f.
\]

SOC is reported but not optimized or gated in this objective.

### 8.3 Full TADF-FoM objective

For the full SOC-inclusive objective:

\[
\mathrm{CEI}_{\mathrm{TADF}}
=
\mathrm{EI}_{\mathrm{FoM}}
\cdot
p_{\Delta E}
\cdot
p_{T_2T_1}
\cdot
p_f
\cdot
p_{\mathrm{SOC},1}
\cdot
p_{\mathrm{SOC},2}.
\]

This objective is scientifically meaningful only when SOC predictions are sufficiently reliable.

## 9. Novelty Score

Novelty is computed as a multi-channel band-pass score rather than a simple distance.

The Gaussian band-pass function is:

\[
g(x;c,s)
=
\exp
\left[
-\frac{1}{2}
\left(
\frac{x-c}{s}
\right)^2
\right].
\]

The substitution-topology novelty is:

\[
N_{\mathrm{subst}}
=
0.40d_{\mathrm{parent}}
+
0.35d_{\mathrm{seed}}
+
0.25d_{\mathrm{seen}},
\]

where:

- \(d_{\mathrm{parent}}\) is the edit distance from the unedited parent;
- \(d_{\mathrm{seed}}\) is the distance to the nearest real seed-family topology;
- \(d_{\mathrm{seen}}\) is the distance to recently accepted candidate edit signatures.

The total novelty score is:

\[
\begin{aligned}
N(x)
=&
0.10N_{\mathrm{id}}
+
0.15N_{\mathrm{train,whole}}
+
0.08N_{\mathrm{train,core}}
+
0.12N_{\mathrm{parent,core}}
\\
&
+
0.18N_{\mathrm{subst}}
+
0.10N_{\mathrm{coretopo}}
+
0.10N_{\mathrm{sym}}
+
0.07N_{\mathrm{edit}}
\\
&
+
0.05\min\{1,3(1-S_{\mathrm{parent,whole}})\}
+
0.05\min\{1,2d_{\mathrm{core,seed}}\}.
\end{aligned}
\]

This structure rewards candidates that are non-identical, distinct from training chemistry, meaningfully edited relative to the parent, topologically interesting, and not redundant with recently accepted candidates.

The novelty boost used in the final score is bounded:

\[
B_{\mathrm{novelty}}
=
1
+
0.15
\cdot
\mathrm{clip}(N(x),0,0.7).
\]

Because the boost is bounded and has a small exponent in the final score, novelty cannot rescue a candidate with zero feasibility or no model trust.

## 10. MR Structural Quality

The MR structural quality score, denoted \(Q_{\mathrm{MR}}(x)\), rewards structural features associated with plausible MR-TADF emitters, including:

1. sufficiently large fused π-core;
2. donor and acceptor co-presence;
3. low sp\(^3\) fraction;
4. rigid core topology;
5. symmetry features;
6. preservation of MR-relevant scaffold character.

This term is heuristic, but it acts as a structural prior:

\[
Q_{\mathrm{MR}}(x)
\in
[0,1].
\]

It penalizes molecules that are formally valid but structurally weak as MR-TADF candidates.

## 11. Applicability Domain and Trust

The applicability-domain score is:

\[
A_{\mathrm{D}}(x)
\in
[0,1].
\]

Candidates below a hard AD threshold are removed from ranking eligibility. Candidates in a soft AD band receive a trust penalty.

The pipeline also computes two trust scores:

\[
T_{\mathrm{parent}}(x)
\]

and:

\[
T_{\mathrm{train}}(x).
\]

The parent trust score evaluates whether the candidate remains meaningfully related to its parent seed. The training trust score evaluates whether the candidate remains within the learned chemical distribution. If either trust score is zero, the candidate is excluded from strict ranking.

## 12. Integrated Final Score

The central ranking score is:

\[
S_{\mathrm{final}}(x)
=
\mathrm{normalize}
\left[
\mathrm{CEI}(x)^{0.6}
\cdot
Q_{\mathrm{MR}}(x)^{0.2}
\cdot
A_{\mathrm{D}}(x)^{0.15}
\cdot
T_{\mathrm{parent}}(x)^{0.3}
\cdot
T_{\mathrm{train}}(x)^{0.2}
\cdot
B_{\mathrm{novelty}}(x)^{0.1}
\right].
\]

This formula has several important consequences.

First, if:

\[
\mathrm{CEI}(x)=0,
\]

then:

\[
S_{\mathrm{final}}(x)=0.
\]

Thus, novelty alone cannot make an infeasible molecule attractive.

Second, if either trust score is zero:

\[
T_{\mathrm{parent}}(x)=0
\quad\text{or}\quad
T_{\mathrm{train}}(x)=0,
\]

then the final score collapses and the candidate becomes ineligible for ranking.

Third, because novelty enters only as a bounded low-exponent boost, the score favors controlled novelty rather than uncontrolled extrapolation.

## 13. Validation Priority Score

The validation priority score is:

\[
S_{\mathrm{val}}(x)
=
\mathrm{normalize}
\left[
S_{\mathrm{final}}(x)^{0.5}
\cdot
N(x)^{0.3}
\cdot
T_{\mathrm{parent}}(x)^{0.2}
\cdot
A_{\mathrm{D}}(x)^{0.2}
\right].
\]

This score answers a different question from the final score.

The final score asks:

\[
\text{Which candidate is best according to the integrated surrogate objective?}
\]

The validation priority score asks:

\[
\text{Which candidate is most worth validating next?}
\]

Thus, \(S_{\mathrm{val}}\) places greater relative emphasis on novelty and validation value, while still requiring predictive promise and applicability-domain credibility.

## 14. Ranking Filters

Before final ranking, candidates must pass integrity and property filters.

For the default non-inverted regime, the ΔE_ST condition is:

\[
0
\leq
\mu_{\Delta E_{\mathrm{ST}}}
\leq
E_{\max},
\]

with a stricter design condition:

\[
0
\leq
\mu_{\Delta E_{\mathrm{ST}}}
<
E_{\mathrm{design}}.
\]

The uncertainty condition is:

\[
\sigma_{\Delta E_{\mathrm{ST}}}
<
\sigma_{\max}.
\]

Under the adaptive objective, the singlet condition is:

\[
S_{\min}
\leq
\mu_S
\leq
S_{\max}.
\]

The T2–T1 filter is applied only when the T2–T1 axis is active:

\[
0
\leq
\mu_{T_2-T_1}
<
\tau_{T_2T_1}.
\]

Trust conditions are:

\[
T_{\mathrm{parent}}(x) > 0,
\]

and:

\[
T_{\mathrm{train}}(x) > 0.
\]

If no candidates pass the strict property filters, property filters may be relaxed, but trust and AD integrity gates remain active. This prevents out-of-domain molecules from being promoted as fallback candidates.

## 15. Exploitation, Exploration, and Control Queues

The scored candidates are partitioned into three disjoint queues.

### 15.1 Exploitation queue

The exploitation queue is:

\[
\mathcal{Q}_{\mathrm{exploit}}
=
\operatorname{Top}_{n}
\left\{
x:
A_D(x)\geq A_{\mathrm{hard}},
T_{\mathrm{parent}}(x)>0,
T_{\mathrm{train}}(x)>0,
S_{\mathrm{final}}(x)>0
\right\},
\]

ranked by \(S_{\mathrm{final}}\).

These are the highest-confidence candidates for immediate external validation.

### 15.2 Exploration queue

After exploitation candidates are removed, the exploration queue is:

\[
\mathcal{Q}_{\mathrm{explore}}
=
\operatorname{Top}_{n}
\left\{
x:
x \notin \mathcal{Q}_{\mathrm{exploit}}
\right\},
\]

ranked by novelty score \(N(x)\), subject to AD and trust eligibility.

These candidates are designed to expand chemical space and improve the next active-learning cycle.

### 15.3 Control queue

After exploitation and exploration candidates are removed, the control queue is selected by parent-core similarity:

\[
\mathcal{Q}_{\mathrm{control}}
=
\operatorname{Top}_{n}
\left\{
x:
x \notin
\mathcal{Q}_{\mathrm{exploit}}
\cup
\mathcal{Q}_{\mathrm{explore}}
\right\},
\]

ranked by parent-core Tanimoto similarity.

These candidates are chemically familiar controls. Disagreement between surrogate prediction and external validation on the control set would indicate model miscalibration even near known chemistry.

## 16. Diversity Selection

The diverse shortlist is constructed by greedy selection. Let \(Q_i\) be the normalized final score of candidate \(i\), and let \(D(i,j)\) be a multi-view distance between candidates \(i\) and \(j\). For a current selected set \(\mathcal{S}\), the next candidate is chosen by:

\[
i^\star
=
\arg\max_{i \notin \mathcal{S}}
\left[
(1-\lambda)Q_i
+
\lambda
\min_{j\in\mathcal{S}}
D(i,j)
\right].
\]

The distance function combines several molecular views:

\[
D(i,j)
=
w_wD_{\mathrm{whole}}(i,j)
+
w_cD_{\mathrm{core}}(i,j)
+
w_eD_{\mathrm{edit}}(i,j)
+
w_pD_{\mathrm{property}}(i,j)
+
w_{ct}D_{\mathrm{coretopo}}(i,j).
\]

Here:

- \(D_{\mathrm{whole}}\) is whole-molecule fingerprint distance;
- \(D_{\mathrm{core}}\) is core-fingerprint distance;
- \(D_{\mathrm{edit}}\) is substitution-topology distance;
- \(D_{\mathrm{property}}\) is distance in predicted-property space;
- \(D_{\mathrm{coretopo}}\) is core-topology distance.

The diversity selector also enforces maximum counts per parent and scaffold family. This prevents a single parent seed or scaffold class from dominating the validation shortlist.

## 17. Definition of a Good Candidate

In v23, a good candidate is not defined by a single predicted property. It is defined by a layered decision function.

A strong candidate should satisfy:

\[
H(x)=1,
\]

\[
\mathrm{CEI}(x)>0,
\]

\[
A_D(x) \geq A_{\mathrm{hard}},
\]

\[
T_{\mathrm{parent}}(x)>0,
\]

\[
T_{\mathrm{train}}(x)>0,
\]

and should achieve a high value of:

\[
S_{\mathrm{final}}(x).
\]

In practical terms, this means the candidate should have:

1. chemically valid MR-TADF topology;
2. no charge or radical character;
3. plausible synthetic accessibility;
4. no duplicate identity with seed or training structures;
5. favorable predicted ΔE_ST;
6. acceptable singlet energy under the adaptive window;
7. useful fOSC and T2–T1 behavior where those axes are reliable;
8. SOC diagnostic or screening value where relevant;
9. controlled uncertainty;
10. strong MR structural quality;
11. high applicability-domain score;
12. positive parent and training trust;
13. useful but not excessive novelty.

## 18. Scientific Interpretation

The mathematical structure of v23 reflects a conservative scientific philosophy.

The generator proposes molecules by chemically meaningful graph edits. The scoring function then asks whether each molecule is simultaneously promising, valid, novel, and reliable. The novelty term encourages exploration, but its bounded contribution prevents uncontrolled extrapolation. The AD and trust terms prevent the model from over-promoting molecules outside the learned domain. The expected-improvement term drives optimization, while the feasibility probabilities enforce photophysical and regime constraints.

Thus, v23 does not claim to autonomously discover validated emitters. It produces ranked hypotheses. The final validation must still be performed externally by DFT, TD-DFT, or experiment.

## 19. Conclusion

The v23 MR-TADF pipeline generates novel molecules through scaffold-aware operator-based graph editing and ranks them through an integrated mathematical score. The design engine combines chemical rules, molecular novelty, surrogate predictions, uncertainty, feasibility probabilities, applicability-domain gating, parent/training trust, and diversity selection.

The central ranking equation is:

\[
S_{\mathrm{final}}(x)
=
\mathrm{normalize}
\left[
\mathrm{CEI}^{0.6}
Q_{\mathrm{MR}}^{0.2}
A_D^{0.15}
T_{\mathrm{parent}}^{0.3}
T_{\mathrm{train}}^{0.2}
B_{\mathrm{novelty}}^{0.1}
\right].
\]

This equation captures the pipeline’s core philosophy: a molecule is valuable only when predicted improvement, physical feasibility, chemical plausibility, novelty, and model reliability align.

v23 is therefore best understood as a rigorous, auditable, reliability-gated hypothesis generator for MR-TADF molecular discovery.
