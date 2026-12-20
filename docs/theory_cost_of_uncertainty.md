# The cost of not knowing the direction

Tightened version (2026-12-21). Statements, proofs, and the simulations that check them.

## 1. Setting and assumptions

**(A1) Model.** Binary attribute s in {0,1}; given s, x in R^d is Gaussian with a shared
covariance:  x | s ~ N(mu + (s - 1/2) delta, Sigma),  Sigma positive definite.
The population separation is D^2 = delta^T Sigma^{-1} delta.

**(A2) Data.** A labelled sample of n points, n/2 per class (balanced, as in the experiments).
Unlabelled data are excluded from Theorem 1; Section 5 treats them.

**(A3) Erasers.** A linear eraser is x -> c + A (x - c) with A in R^{d x d}. Its residual
separation is the population Mahalanobis separation left after the map,
    Delta^2(A) = (A delta)^T (A Sigma A^T)^+ (A delta),     R(A) = Delta^2(A) / D^2.
For Gaussian classes the best linear classifier on the edited data has accuracy
Phi(sqrt(R D^2)/2), and held-out leakage is monotone in R in every setting we measured
(Spearman 0.97 to 0.99).

**Lemma 0 (every linear eraser removes a subspace).** Let z = Sigma^{-1/2} delta (so |z|^2 = D^2)
and M = range(Sigma^{1/2} A^T). Then Delta^2(A) = |P_M z|^2. Hence an eraser of rank d - k
acts on the separation exactly as removing the k-dimensional subspace S = M-perp in whitened
coordinates: R(A) = |P_{S-perp} z|^2 / D^2.
*Proof.* Write B = A Sigma^{1/2}. Then A delta = B z and A Sigma A^T = B B^T, so
Delta^2 = z^T B^T (B B^T)^+ B z = z^T P_{range(B^T)} z. range(B^T) = range(Sigma^{1/2} A^T) = M. QED

So "an eraser that removes k dimensions" means any linear map of rank d - k; projections,
oblique projections (LEACE), and products of them (INLP, the hybrid) are all covered.

**(A4) Procedures.** A procedure maps the labelled sample (and possibly independent random
bits) to an eraser A. It is *affine-equivariant* if transforming the data by an invertible
affine map g(x) = G x + h transforms the eraser accordingly: A(g D) = G A(D) G^{-1}.
LEACE (without shrinkage), mean-difference projection after whitening with the sample
within-class covariance, INLP with unregularised probes, and any procedure built only
from sample means and sample covariances in this way are affine-equivariant. With known
Sigma = I, *orthogonal* equivariance (G orthogonal) is the relevant property.

## 2. Main result

Let r_1(n) = E[ sin^2 angle(delta, delta_hat) ] for delta_hat = delta + eps,
eps ~ N(0, (4/n) I_d), |delta| = D (the whitened problem; by symmetry r_1 depends only on
n, d and D^2).

**Theorem 1.** Under (A1)-(A3), let a procedure be affine-equivariant (A4) and always
output an eraser of rank at least d - k. Then for every (mu, delta, Sigma) with
separation D^2,
    E[ R(A) ] >= r_1(n) * (d - k) / (d - 1).
The bound is attained (Proposition 3).

**Proof.**
*Step 1 (risk is constant on orbits).* Under g, the parameters map to
(G mu + h, G delta, G Sigma G^T), the data distribution maps accordingly, and
R(G A G^{-1}; G delta, G Sigma G^T) = R(A; delta, Sigma). (Use Lemma 0: with
O = (G Sigma G^T)^{-1/2} G Sigma^{1/2}, which is orthogonal, the new whitened direction is
O z and the new subspace is range((G Sigma G^T)^{1/2} G^{-T} A^T) = O M, because
(G Sigma G^T)^{1/2} G^{-T} = (G Sigma G^T)^{-1/2} G Sigma = O Sigma^{1/2}. Hence
|P_{OM} O z| = |P_M z|. Arguing through Lemma 0 avoids pseudo-inverse identities that fail
for singular A Sigma A^T.)
Equivariance therefore gives risk(G delta, G Sigma G^T) = risk(delta, Sigma). The affine
group acts transitively on {(delta, Sigma): delta^T Sigma^{-1} delta = D^2} (map Sigma to I,
then rotate), so the risk depends on D^2 only. It suffices to bound it at Sigma = I.

*Step 2 (reduce to a Bayes problem).* At Sigma = I, an affine-equivariant procedure is in
particular orthogonally equivariant, so its risk is the same for every delta on the sphere
|delta| = D, and therefore equals its Bayes risk under the uniform prior pi on that sphere.
That Bayes risk is at least the Bayes risk of the best procedure of any kind.

*Step 3 (sufficiency and the posterior).* With Sigma = I, the sample splits into the
difference of class means delta_hat ~ N(delta, (4/n) I), the overall mean (whose law depends
on mu only) and the within-class scatter (whose law depends on neither). So the posterior of
delta depends on the data only through delta_hat. Under pi it is the von Mises-Fisher
distribution on the sphere with mean direction u = delta_hat/|delta_hat| and concentration
kappa = n D |delta_hat| / 4. It is invariant under rotations fixing u, so its second moment is
    M = E[delta delta^T | delta_hat] = a u u^T + b (I - u u^T),
    a = E[(delta . u)^2 | delta_hat],   b = (D^2 - a)/(d - 1).
Moreover a >= D^2/d >= b: the density of t = (delta . u)/D is proportional to
e^{kappa t} (1 - t^2)^{(d-3)/2}; symmetrising in t gives a weight cosh(kappa t) that increases
in |t|, so E[t^2] is at least its value 1/d at kappa = 0.

*Step 4 (optimal subspace).* By Lemma 0 an eraser of rank d - k leaves
R = 1 - |P_S delta|^2 / D^2 for a k-dimensional S (removing more only helps, so take
dim S = k). Given delta_hat, the posterior expected capture is tr(P_S M), which by Ky Fan's
maximum principle is at most the sum of the k largest eigenvalues of M, namely a + (k - 1) b
(because a >= b). Hence
    E[R | delta_hat] >= 1 - (a + (k-1) b)/D^2 = (1 - a/D^2) (d - k)/(d - 1).

*Step 5 (average).* Taking expectations, E[R] >= (1 - E[a]/D^2)(d - k)/(d - 1). Finally
1 - E[a]/D^2 is the Bayes risk of the best rank-one eraser (k = 1 in Step 4, attained by
S = span(u)), which equals E[sin^2 angle(delta, delta_hat)] = r_1(n), since the risk of
"remove u" is the same for every delta by symmetry. QED

**Corollary 2 (dimensions needed).** For an affine-equivariant eraser to reach
E[R] <= r with n labels it must remove
    k >= 1 + (d - 1) (1 - r / r_1(n))
dimensions. Beyond the first direction, each removed dimension lowers the expected residual
by only r_1(n)/(d - 1).
Example (Pythia-70M, Bias in Bios, d = 512, D^2 = 34.8, n = 50): r_1 = 0.54, and r = 0.08
requires k >= 437.

**Proposition 3 (tightness).** Remove u = delta_hat/|delta_hat| together with k - 1 directions
drawn uniformly (Haar) from the orthogonal complement of u, in whitened coordinates. Given
delta_hat, the random directions capture on average (k-1)/(d-1) of |P_{u-perp} delta|^2, whose
posterior mean is (k - 1) b; so the conditional capture is exactly a + (k - 1) b and the
procedure attains the bound. It is equivariant, so its risk is the same for every delta:
Theorem 1 is tight for every delta, not only on average.

**Proposition 4 (closed form for r_1).**
    r_1(n) = E[ Q / (Q + (D + sigma Z)^2) ],   Q ~ sigma^2 chi^2_{d-1},  Z ~ N(0,1) independent,
with sigma^2 = 4/n (decompose eps into its component along delta and the rest). Replacing the
ratio by the ratio of expectations gives the label-count law
    r_1(n) ~= (d - 1) sigma^2 / (D^2 + d sigma^2) ~= 1 / (1 + n D^2 / (4 d)).
This step is an approximation (exact as d grows, since Q/d concentrates); in simulation it is
within 0.004 (d = 200; below).

## 3. What the theorem does not cover

- **Shrinkage.** LEACE with shrinkage toward a multiple of the identity is equivariant only
  under orthogonal maps and scalings, not general affine maps: the target is a weak prior.
  Its effect vanishes as the shrinkage goes to 0 (ours is 1e-2).
- **Non-Gaussian data.** Lemma 0 and Steps 1-2 need no Gaussianity; Step 3 (sufficiency of
  delta_hat and the symmetric posterior) does. On Qwen the law fits with an effective
  dimension of 0.6 to 0.8 d, consistent with strongly non-Gaussian, low-rank activations.
- **Leakage.** The theorem bounds the expected residual separation. Translating it into a
  bound on expected leakage needs concentration of R (it concentrates as d grows); we report
  leakage empirically.

## 4. Priors beat the bound

A procedure that is told where delta lies is not equivariant. If delta lies in a known
subspace A of dimension k_A with coverage c_A = |P_A z|^2/D^2 (whitened), removing A leaves
1 - c_A for every n, and removing A and then estimating the direction in the complement
leaves approximately
    r_H(n) = (1 - c_A) / (1 + n (1 - c_A) D^2 / (4 (d - k_A))),
which is the hybrid law (checked on 318 points, correlation 0.996). The value of a prior at
target r is the gap k*(n, r) - k_A(r) in removed dimensions.

## 5. Unlabelled data can beat the bound, and why

Unlabelled points also transform under the affine group, so procedures that use them can be
equivariant; but the reduction in Step 3 fails, because unlabelled data are informative about
delta: their covariance is Sigma + delta delta^T / 4 (a rank-one spike along the attribute) and
their distribution is a two-component mixture. The posterior given delta_hat *and* the
unlabelled sample is no longer symmetric about u, and the bound can be beaten. This is the
formal reason a dictionary learned from unlabelled activations can act as a prior.

## 6. Checks

Simulation A (isotropic, d = 200, D^2 = 20, 300 trials per cell): the procedure of
Proposition 3 against the bound.
    n = 20:  r_1 0.663 (law 0.667);  k = 20: 0.597 vs 0.600;  k = 100: 0.336 vs 0.333;  k = 180: 0.066 vs 0.067
    n = 100: r_1 0.286 (law 0.286);  k = 20: 0.258 vs 0.259;  k = 100: 0.144 vs 0.144;  k = 180: 0.029 vs 0.029
    n = 500: r_1 0.074 (law 0.074);  k = 20: 0.067 vs 0.067;  k = 100: 0.037 vs 0.037;  k = 180: 0.008 vs 0.007

Simulation B (anisotropic unknown Sigma, d = 60, D^2 = 12, 400 trials per cell); residual in the
population metric, bound from the oracle r_1:
    n = 120  oracle Sigma:          k = 15: 0.108 vs 0.107;  k = 30: 0.072 vs 0.071;  k = 45: 0.035 vs 0.036
             Sigma from the labels:  k = 15: 0.107 vs 0.107;  k = 30: 0.073 vs 0.071;  k = 45: 0.036 vs 0.036
             Sigma from 2000 unlabelled: k = 15: 0.096 vs 0.107;  k = 30: 0.058 vs 0.071;  k = 45: 0.028 vs 0.036
    n = 400  all three within 0.001 of the bound.
Affine-equivariant use of the labelled covariance attains the bound (Theorem 1); the unlabelled
covariance beats it at small n (Section 5).

Real data (Pythia-70M, Bias in Bios, whitening with the population within-class covariance, 2 reps):
    n = 50:  k = 100: 0.412 vs 0.403;  k = 200: 0.303 vs 0.305;  k = 300: 0.187 vs 0.207;  k = 400: 0.099 vs 0.110
    n = 250: k = 100: 0.149 vs 0.147;  k = 200: 0.117 vs 0.111;  k = 300: 0.079 vs 0.076
The SAE atom span at n = 50, k = 200 leaves 0.090: a third of the best prior-free value.
With whitening estimated from unlabelled data the practical eraser falls below the line
(0.136 at n = 50, k = 200), as Section 5 predicts; in held-out leakage the gain is small
(0.812 against 0.819 for random spans; atom span 0.705).
