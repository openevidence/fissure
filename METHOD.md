# How FISSURE infers a partition

FISSURE lets a random walk run over the observations and asks of two neighbouring groups of rows: does the walk notice a border between them, and do the rows themselves look like one population or two? It joins groups without a border until every remaining pair shows one.

1. **Contacts.** Build a reversible walk between the observations. Its reach adapts to the local density.
2. **Proposals.** Cut the walk's graph into small connected pieces. This stage proposes borders; it does not decide that a population exists.
3. **Merging.** Compare neighbouring pieces with one equation at every size. Join the strongest contact without a border, update its contacts and repeat.
4. **Every group on its own.** A group found among others is fitted again on its own rows, until nothing splits any more. What holds for a table holds for each of its groups.
5. **Names.** Parts of one group that lie closer together than half the typical distance between two rows are reported under one name. The finer cut keeps them apart.
6. **Hierarchy and prediction.** Order the groups into a tree. A new query does not change the fit.

No reference labels, requested number of groups, resolution or validation split enters the fit.

## The decision in one line

For two adjacent blocks let $R$ be the effective resistance of the walk between them, $M$ the harmonic mean of their volumes, $P$ the width of the passage and $J$ a correction for unequal steps. The **exchange** and the merge rule are

$$
b=\log\frac{3JRP^2}{M},\qquad \text{join if } b+S\ge 0 .
$$

$b$ compares how long the walk remembers on which side it started with how much can cross the passage. It is low when the passage is narrow *for the time the walk takes to find it*: a long tube has a small cross-section too, but its far ends take long to reach it. $S$ is the support that the positions and spreads of the rows give to a single population. It is zero for a continuous surface, whatever its length.

This is a dimensionless model comparison, **not** a p-value. The diffusion identities below are exact. The reference process, the local search and the likelihoods are choices.

## The empirical measure

Write $N$ for the row count, $D$ for the input dimension, $d$ for the numerical affine rank and $n$ for the number of graph sites. One row is one observation. Repeated coordinates have one address with their full count. The only fit on a single support location has one group. A table of a few distinct rows that are each repeated exactly has one group as well, and FISSURE says so in a warning. Its points have distances between them but no spread within, so nothing tells whether these distances are large. The categories of a one-hot column are the case where all distances are equal, and there the right answer is one group. As the result must not depend on scale, $M$ centres at equal distances, each repeated 100 times, are that same table and get the same answer.

[The row index](src/fissure/_support.py) subtracts the midpoint of each column's range, divides all columns by **one** maximum absolute deviation and then centres the matrix. This avoids both implicit feature scaling and the loss of small distances to a common offset. A constant table uses a unit divisor. The sum of the normalized binary64 inputs is exact before the final division: split mantissas into two 30-bit parts, count in signed integers by exponent, then combine in arbitrary precision. Sort on squared radius, then the full row.

If $X$ is the centred matrix, repeated QR reductions preserve $X^T X$ without forming that product. Keep the singular values $s_i>\epsilon\min(N,D)s_1$ of the final factor, where $\epsilon$ is the binary64 machine precision. This is a rank convention, not a choice of explained variance. Neighbours use the original normalized coordinates. The statistical comparison uses all retained directions. The representation supplied by the caller still matters.

### When the graph cannot address every location

A packed unsigned 16-bit neighbour address has $C=65{,}536$ values. This is a memory choice, **not a statistical resolution**. Up to that many distinct points, every point has its own site. Above it, FISSURE approximates the support as follows.

* Put $h=\lfloor\sqrt C\rfloor$ seeds at the mid-quantiles of the ordered distinct locations and associate every other location with its nearest seed.
* For the remaining locations, let $g(i)$ be the seed, $l_i$ the squared distance to it, $n_g$ the number in cell $g$ and $G$ the number of nonempty cells. Give the projection onto cell intercepts and the residual squared-distance column unit total mass each:

$$
w_i=\frac{1}{G n_{g(i)}}+
\frac{(l_i-\bar l_{g(i)})^2}{\sum_j(l_j-\bar l_{g(j)})^2}.
$$

* Omit the second term when its column is zero. Choose $t$ so that $\sum_i t w_i/(1+t w_i)=C-h$ and integrate the resulting masses at half-integers in the cumulative order. Weights below one prevent duplicate seats. This is deterministic quadrature.
* Assign **each** location to its closest chosen site. Replace each site by the mean of all its original rows, and record the mean squared distance $\sigma_i^2$ of these rows from it. Distances between sites add $\sigma_i^2+\sigma_j^2$, so that they estimate the expected squared distance between two of their rows. Keep a site for every row; use all raw rows in later block statistics.

The approximation can mix two populations in one cell, and no merge can undo that loss. Therefore a packed table is not the last word on what lies inside its groups.

**Every group again at its own resolution.** A group $g$ with $N_g$ rows was given $C_g$ of the $C$ sites. A table of its own would have $\min(N_g,C)$. Where that is at least twice as many, the group is fitted again on all of its rows, and the result replaces it in the hierarchy; the other groups keep the sites they have. This repeats inside the results. Each pass at least doubles the resolution, so a row is read at most $\log_2(N/C)$ times more, usually once.

The new table shows more detail, but it must not lower the bar for a name: seen on its own, a group has no neighbours to be compared with, and small differences would look large. So its borders are named on the scale of the table it came from. Two groups that all directions show remain two when they are farther apart than $T_g/2$ of that table (see below). What only few directions show must also be distinct next to the other groups. The factor 2 is a choice. With 1 the results in our tests hardly change and the fit takes longer; with 4 groups between two and four times too coarse are not fitted again, and rare populations in them are lost.

The capacity still matters: each group is again limited to $C$ sites, so a small population inside one group of many more than $C$ rows can remain hidden.

[Neighbour search](src/fissure/_knn.py) ranks by direct squared distance. Distances that rounding cannot tell apart — including any tie straddling the support boundary between rank $m-1$ and rank $m$, probed via $\min(n-1, \lceil \max_i w_i \rceil + 1)$ neighbours — form a tie shell, which enters the contacts as a whole, without a hash or a random order, preserving exact reflection and row-permutation invariance. A spatial index and coordinate boxes prune on strict inequality only. CUDA uses batched binary64 products, reorders a shortlist by direct distances and checks the gap to the next site against a forward-error estimate. These are ways to compute a neighbourhood, not separate clustering models.

## What counts as contact

[The graph](src/fissure/_graph.py) uses Euclidean radii $r_{ij}$, with $j$ indexing neighbour order in this paragraph. Partition the mutual pilot contact graph into maximal biconnected blocks, and within each block of size $n_b$ fit a local inverse dimension at $p=\min(n_b-1,\lceil 2\log n_b\rceil)$. For uniform points in a ball of intrinsic dimension $d_{\ast}$, $\log(R/r)$ is exponential with mean $1/d_{\ast}$. Average $\log(r_{ip}/r_{ij})$ over sites in the block and ranks $j<p$. Constrain the estimate to $[1/d,1]$; use $1/d$ if there is no interior rank. As the pilot covers the support, replace the same fraction $p/(n_b-1)$ of the estimate by $1/d$. Call the result $\eta$.

The pilot mass $k_0=2\log n$ sets the empty-ball probability $e^{-k_0}=n^{-2}$ in a homogeneous Poisson model. A union bound over $n$ such balls gives $1/n$. Equate relative variance $k_0/k$ to a first-order boundary term $(k/n)^\eta$. This gives

$$
\beta=\min\left(n-1,\ k_0(n/k_0)^{\eta/(1+\eta)}\right),\qquad k=\lceil \beta\rceil.
$$

Let $x_i$ be the sites, $c_i$ their counts, $p_i=c_i/N$, $\delta_i=x_i-x_{i1}$ the displacement to the nearest other site and $\rho_i=\Vert \delta_i\Vert$. The heat kernel compares the excess squared distance over $\rho_i^2$. Its local scale is the median excess, limited by what a single occupied step can resolve.

To compute that limit, take the midpoint $m$ of two independent draws from the centred site measure with covariance $\Sigma$. The difference of squared distances to $m$ is $\Delta_i-2\delta_i^T m$, where $\Delta_i=\Vert x_i\Vert^2-\Vert x_{i1}\Vert^2$. Its second moment is $\Delta_i^2+2\delta_i^T\Sigma\delta_i$. In a unit ball the minimum enclosed volume of $n-1$ independent points has the $\mathrm{Beta}(1,n-1)$ law. Its $2\eta$ moment gives the expected squared nearest radius. Use its reciprocal $G$ only for the extrapolated fraction of the ball:

$$
G=\frac{\Gamma(n+2\eta)}{\Gamma(n)\Gamma(1+2\eta)},\quad q=\frac \beta{n-1},\quad
L^2=\sum_i p_i\left[q\rho_i^4+(1-q)G(\Delta_i^2+2\delta_i^T\Sigma\delta_i)\right].
$$

$L$ has units of squared distance. Set $s_i=\min(L,\mathrm{median}_j(r_{ij}^2-\rho_i^2))$ and use the closed neighbourhood

$$
H_{ii}=1,\qquad H_{ij}=\exp[-(\Vert x_i-x_j\Vert^2-\rho_i^2)/(2s_i)]
$$

on the selected neighbours and zero elsewhere. The symmetric contact measure on the union of the two directed lists is

$$
W_{ij}=\tfrac12(c_i+c_j)\langle H_i,H_j\rangle ,\qquad W_{ii}=0.
$$

The dot product counts shared destinations with heat weights. Weights below the rounding unit of the kernel's own maximum are dropped. Every connected component is fitted on its own: the walk never leaves it.

Let $V_i=\mathbb E[\Vert x_i-x_j\Vert^2\mid i]$ under a step of this walk. A site whose neighbours all coincide with it gets the mean of the others. With $l_{ij}^2=(V_i+V_j)/2$, the energy conductance is $E_{ij}=W_{ij}/l_{ij}^2$ and the perimeter weight is $T_{ij}=W_{ij}/l_{ij}$. They discretize squared and absolute gradients. A resistance times a volume is a squared length.

The clock accounts for seeing long jumps more often when time advances by squared displacement. For a site with elapsed squared displacement $e_i=\sum_j W_{ij}\Vert x_i-x_j\Vert^2>0$, the length-biased jump duration is $r_i=\mathbb E[\Vert x_i-x_j\Vert^4\mid i]/V_i^2\ge 1$. Take the $e_i$-weighted median:

$$
J=\mathrm{wmedian}_{e_i}(r_i).
$$

A few sites with extreme jumps cannot change the clock of all others.

## Which borders are considered

[The search](src/fissure/_propose.py) starts with one-step Markov stability, also called modularity. Write $D_i=\sum_j W_{ij}$, $V_A=\sum_{i\in A}D_i$ and $V=\sum_i D_i$. A move of site $i$ into block $A$ after removing it from its old block scores $V W(i,A)-D_i V_A$. A new singleton scores zero. Accept only positive gains. Refine inside each parent, contract the pieces and polish again on expansion. A sweep of a relaxed eigenvector proposes bipartitions with $V_A V_B>V W(A,B)$. Repeat until neither pass changes the partition.

Modularity alone can miss small communities. For a parent with volume $U$, let $r$ be the probability that the walk stays in it. For a proposed child, let $X$ be its indicator, $p=\mathbb E X$ and $q=1-p$ under the parent's stationary mass, and let $Y$ indicate that the step stayed. Then $\mathcal A=\mathrm{Var}(\mathbb E[X\mid Y])=\mathrm{Cov}(X,Y)^2/(r(1-r))$ is what the return already tells. With $c=W(A_1,A_2)/U$ and the binary entropy $H(p)$, split where

$$
\mathcal A+(pq-\mathcal A)\,rH(p)-\left(1+\log\frac VU\right)c
$$

is largest and positive: count variation predicted by the return once, reward the remaining variance by the retained fraction of the entropy, and charge a crossing one visit plus the surprise of the parent address. The order of the sweep comes from the same objective with the entropy at its upper bound $\log 2$, which adds a rank-one term to the normalized Laplacian.

These **coarse groups** are the first proposal. Each is cut further where the side of a neighbour tells more than the softest mode of the group alone would. Let $f$ be the slowest mode of the walk inside a group and $\rho$ its autocorrelation over one step. If the sides of a cut $(p,q)$ were only the sign of a Gaussian field with this autocorrelation, their correlation over a step would be

$$
r_{\mathrm{cop}}(p,\rho)=\frac1{2\pi pq}\int_0^\rho\frac{\exp(-z_p^2/(1+u))}{\sqrt{1-u^2}}\,du ,\qquad z_p=\Phi^{-1}(p).
$$

Cut along $f$ where the observed correlation $r_{\mathrm{emp}}$ exceeds both $1/2$ and $r_{\mathrm{cop}}$ and the gain $pq\,(r_{\mathrm{emp}}-r_{\mathrm{cop}})$ is largest, and repeat inside the pieces. Below a correlation of one half, a neighbour's side predicts a row's side worse than the majority does. The results are the **pieces** from which merging starts.

A population that is inseparable in the proposals cannot later be recovered by merging them.

## The walk between two blocks

Restrict the graph to the two blocks and recompute the degrees $D$ and side volumes $V_A,V_B$. Set

$$
M=(1/V_A+1/V_B)^{-1},\quad g_i=D_i\begin{cases}1/V_A&i\in A,\\-1/V_B&i\in B.\end{cases}
$$

The vector $g$ injects one unit of current on one side and removes it on the other. With $L_E=\mathrm{diag}(E\mathbf1)-E$, solve $L_Eu=g$ up to a constant. The effective resistance is $R=g^Tu$. For the centred, normalized side indicator $f=\sqrt M\,D^{-1}g$ the total memory of the side is

$$
\tau=\int_0^\infty\langle f,\exp(-tD^{-1}L_E)f\rangle_D\,dt=MR.
$$

To see this, expand in the eigenvectors of $D^{-1/2}L_E D^{-1/2}$. The zero mode vanishes and each remaining mode integrates to its inverse eigenvalue. In a smooth medium, model the loss of memory across a perimeter $P$ by the displacement scale of diffusion, $(P/M)\sqrt t$. Nonnegative memory and integration give

$$
\tau\ge\int_0^{(M/P)^2}(1-(P/M)\sqrt t)\,dt=\frac{M^2}{3P^2}.
$$

This explains the three in $b$. The square-root bound is a **reference assumption**, not a theorem for arbitrary finite graphs. For two halves of a long uniform strip with Gaussian steps in $D$ dimensions, $b=\log(4J/\pi)$ with $J=1+2/D$: cutting a uniform medium shows no border, with a margin of at least $\log(4/\pi)$.

### Stable resistance

Let $c$ indicate the left side, $a=L_E c$ and $C=c^T L_E c$. The conductance $C$ of the cut may be smaller than the rounding unit of a site's total degree. Sum it directly across the cut. Eliminating the jump along $c$ gives

$$
(L_E-aa^T/C)z=g-a/C,\qquad CR=1+C(g-a/C)^Tz .
$$

Solve in degree-scaled coordinates, projecting out both side constants, by conjugate gradients. The code stores $Cu$ and the **residual** $e=CR-1$: the energy that the current spends inside the blocks, relative to that at their contact. It is never a difference of nearly equal resistances.

### How wide is the passage?

Order the sites by voltage. For each distinct level let $F$ be the current that crosses it, $M_h$ the harmonic volume of its two sides and $A_h$ the sum of perimeter weights across it. A segment tree adds each contact to all levels it crosses, without differences of large sums. There are two readings of the width.

* The **mean contour** weighs every level by the power spent there: $\bar A=\int A_hF\,dh/\int F\,dh$.
* The **thinnest contour** discounts a level that carries little of the current or that does not separate the two sides, $\rho_h^2=F^2M/M_h$: $\check A=\min_hA_h/(F\rho_h)^2$. The input boundary takes part, with both factors one. Per unit of the current that all levels carry on average, $\bar F=\int F^2dh/\int F\,dh$, this reading is $\check A/\bar F$.

A minimum over many levels is biased: with few rows, some level always looks thin. So the passage is as wide as its mean contour, unless the rows that cross it say otherwise. Let $f_i$ be the contact of site $i$ (holding $c_i$ rows) with the other side, with total one-sided crossing weight $W(A,B)=\sum_{i\in A} f_i$. To first order, $m=W(A,B)^2/\sum_{i\in A\cup B}(f_i^2/c_i)$ effective rows set the passage. If it were as wide as the mean contour, $mu$ rows would be expected, $u=\bar A\bar F/\check A$. A Poisson count of $m$ speaks against that with $m(u-1-\log u)$ nats. A gap can appear by chance in every region that should hold $mu$ rows, and the $n$ rows of both blocks have $a=\max(1,n/(mu))$ of them. With the resulting odds $\omega=e^{m(u-1-\log u)}/a$ of the narrow reading,

$$
\log P=\frac{\omega}{1+\omega}\log\frac{\check A}{\bar F}+\frac{1}{1+\omega}\log\bar A .
$$

No passage is narrower than its thinnest contour. Where $\bar A<\check A$, the sides themselves thin out, as the arms of a heavy-tailed cloud do, and $P=\check A$.

## The exits of a block

A block may be open to all others together although each single contact is narrow: the level of one factor in a product of many has contacts with every other level. When independent factors have unequal numbers of levels, a coarser factor changes less often per step than a finer factor. To normalize unequal refresh rates without tuning parameters, let $X_c$ be the site coordinates centred under the stationary law $\pi_i = D_i / V$ and scaled by their stationary RMS norm $\sigma_X = \sqrt{\mathbb E_\pi[\|X_c\|^2]}$, let $U = (I - D^{-1}W)X_c$ be the expected one-step displacement, and define the symmetric second-moment matrices $\Sigma = \mathbb E_\pi[X_c^T X_c]$, $B = \mathbb E_\pi[X_c^T U] = V^{-1} X_c^T(D - W)X_c$, and $Q = \mathbb E_\pi[U^T U]$. On each interior contact $(i,j)$ with displacement $\delta_{ij} = X_{c,i} - X_{c,j}$, the inverse characteristic forecast time is

$$
\lambda_{ij} = \frac{\delta_{ij}^T Q \delta_{ij}}{\delta_{ij}^T B \delta_{ij}},
$$

which is invariant to translation, scaling, orthogonal rotation, and row or column permutation, and reduces identically to a constant when all directions relax at the same rate. On the outgoing contacts of block $A$, diagonal multi-column steps can mix fast tangential modes with the slow exit direction and inflate $\lambda_{ij}$ by Cauchy–Schwarz heterogeneity. Let $x_{c,i} = x_i - \bar x_\pi$ be the stationary-centred site coordinates, $\hat u_A = \mu_{\pi,A} / \|\mu_{\pi,A}\|$ the unit stationary mean direction of $A$ in centred coordinates ($\mu_{\pi,A} = \sum_{i\in A}\frac{D_i}{V_A} x_{c,i}$), $s_i = x_{c,i} \cdot \hat u_A$ the projected site coordinates, and $w_{ij} = E_{ij} u_i^2$ the mouth exit-flux weight from the grounded voltage $u$ already solved by conjugate gradients (with $u = 0$ outside $A$ and stationary mean $H_A = C_A R_A$). The variance-capped one-step exit rate along $\hat u_A$ is

$$
\lambda_\tau^{-1}(A) = \frac{\min\!\left(2\,\hat u_A^T \Sigma \hat u_A,\; \mathbb E_{\mathrm{exit}}\big[(\delta_{ij}\cdot \hat u_A)^2\big]\right)}{2\,\hat u_A^T B \hat u_A},
$$

and weighting within-block motion $s_{\mathrm{in},A} = \frac{1}{V_A}\sum_{i\in A} D_i(s_i - \mu_{s,A})^2$, $B_{\mathrm{in},A} = \frac{1}{V_A}\sum_{i<j\in A} W_{ij}(s_i - s_j)^2$ against cross-boundary motion $B_{\mathrm{cross},A} = \frac{1}{V_A}\sum_{i\in A,\,j\notin A} W_{ij}(s_i - s_j)^2$ gives the energy-weighted exit clock

$$
\lambda_{\mathrm{exit}}^{-1}(A) = \min\!\left(\lambda_\tau^{-1}(A),\; \frac{s_{\mathrm{in},A} + B_{\mathrm{cross},A}\,\lambda_\tau^{-1}(A)}{B_{\mathrm{in},A} + B_{\mathrm{cross},A}}\right).
$$

On any single-factor categorical split of arbitrary marginal skewness or cardinality, $s_{\mathrm{in},A} = B_{\mathrm{in},A} = 0$ so $\lambda_{\mathrm{exit}}^{-1}(A) = \lambda_\tau^{-1}(A) = \lambda_f^{-1}$ identically; on separated high-dimensional continuous clusters where most Dirichlet energy along $\hat u_A$ lies inside $A$, $B_{\mathrm{in},A} \gg B_{\mathrm{cross},A}$ so $\lambda_{\mathrm{exit}}^{-1}(A)$ is capped by the local within-cluster relaxation time $s_{\mathrm{in},A}/B_{\mathrm{in},A}$ without inter-cluster inflation, while low-dimensional manifolds where $s_{\mathrm{in},A}/B_{\mathrm{in},A} > \lambda_\tau^{-1}(A)$ remain capped at $\lambda_\tau^{-1}(A)$. Accumulating in one edge pass

$$
P_A = \sum_{i,j\in A} \frac{W_{ij}}{\lambda_{ij}}, \qquad
J_A = \sum_{\substack{i<j \\ i,j\in A}} \frac{E_{ij}(u_i - u_j)^2}{\lambda_{ij}} + \lambda_{\mathrm{exit}}^{-1}(A)\sum_{i\in A,\, j\notin A} E_{ij} u_i^2, \qquad
\ell_A^2 = \left(1 - \frac{V_A}{V}\right) H_A^2 \frac{P_A}{J_A},
$$

gives $\ell_A^2 = 2\,\mathrm{var}_\pi(A)$ exactly inside any subset of levels of any product factor, where $\mathrm{var}_\pi(A) = \sum_{i\in A}\frac{D_i}{V_A}\|x_i - \mu_{\pi,A}\|^2$ is measured under the same stationary law $\pi$ as the walk (and naturally excludes within-cell Voronoi spread on packed supports). For tall tables ($n \ge d$), $B$ and $Q$ are evaluated in 64-column slabs via $G = V^{-1}(D-W)X_c$ and $H = V^{-1}(D-W)U$ without ever allocating a $d \times d$ matrix; for wide tables ($n < d$), the exact dual Gram form $G_{XX} = X_c X_c^T$ avoids $d \times d$ storage entirely.

A real group holds the walk longer. So does a crowd of rows that chance makes: $m$ rows where $m/t$ are expected have exits that resist $t$ times as well. A Poisson count of mean $m/t$ reaches $m$ at a price of $m(\log t-1+1/t)$ nats, and a table has $Nt/m$ places where $m/t$ rows are expected. The largest crowd that chance makes has

$$
m\left(\log t_m-1+\frac1{t_m}\right)=\log\frac{Nt_m}m .
$$

For eight of 10,000 rows $t=7.4$, for a thousand of them $1.07$. A single row is a crowd of any size. Write $a_A = \log(2\,\mathrm{var}_\pi(A)/\ell_A^2)$ and call $A$ open when $a_A + \log t_{n_A} \ge 0$. When no pair is joined by the direct contact rule above, the strongest forest contact between two mutually open blocks ($\min(a_A, a_B) + \log t_{\min(n_A,n_B)} \ge 0$) is joined first. If no mutual pair qualifies (and outside held-out passage checks), the strongest forest contact where one open block $s$ with multiple live exit partners exits into its dominant live partner $p$ ($f_{s\to p} = \max_h f_{s\to h}$, with $f_{s\to h} = (\sum_{i\in s,j\in h} E_{ij}u_i^2)/(\sum_{i\in s,j\notin s} E_{ij}u_i^2)$) satisfies

$$
a_s - \max\!\left(0,\log\frac{\mathrm{var}_\pi(s)}{\mathrm{var}_\pi(p)}\right)\mathbf{1}_{\mathrm{var}_\pi(p)>0} + \log f_{\mathrm{closed}}(s\to p) + \log t_{n_s} \ge 0,
$$

where $f_{\mathrm{closed}}(s\to p) = f_{s\to p} / \sum_{h\text{ closed}} f_{s\to h}$ (the share of $s$'s closed-target exit flux reaching $p$, or $f_{s\to p}$ if $p$ is open), closing one contact at a time before direct contact testing resumes. The variance cap prevents a wider cloud from absorbing a tighter closed group, while $f_{\mathrm{closed}}$ prevents a small open cluster leaking evenly across multiple closed clusters from collapsing into one of them.

### Unimodal tail sectors without tuning parameters

On heavy-skewed high-dimensional clouds (such as independent $\mathrm{Gamma}(0.3)$ or $\mathrm{Weibull}(0.7)$ coordinates), the largest coordinate in each row carves out $d$ coordinate-maximum starburst rays. Isolating any pair of rays omits the bulk near the origin, creating a false pairwise chasm while 1D diffusion down each ray resists aggregate exit. When velocity-clock exits stall, FISSURE checks each remaining forest contact $(A, B)$ with the exact, knot-free Grenander (1956) Least Concave Majorant (LCM) of the right-tail empirical CDF on $t \ge \mathrm{median}(t)$: along any chord $[x_a, x_c]$ of the LCM with interior point $x_m$, conditional on the order statistics $(x_a, x_m, x_c)$ the interior counts $n_1 = k_m - k_a - 1$ and $n_2 = k_c - k_m - 1$ ($n = n_1 + n_2$) have exact binomial log-likelihood ratio against every non-increasing density

$$
T(a, m, c) = n_2 \log\frac{n_2 / n}{p_0} + n_1 \log\frac{n_1 / n}{1 - p_0}, \qquad p_0 = \frac{x_c - x_m}{x_c - x_a},
$$

penalized by the exact two-endpoint multiscale scan bound $2\log(e M / n)$ over the $M$ right-tail points. A contact $(A, B)$ is closed when (i) neither block exhibits a positive excess bump along its ray $\mathbf u_A = (\mu_A - \mu_{\mathrm{all}})/\Vert\mu_A - \mu_{\mathrm{all}}\Vert$ on all rows, and (ii) neither direction $\pm\mathbf u_{AB} = \pm(\mu_A - \mu_B)/\Vert\mu_A - \mu_B\Vert$ exhibits a positive excess bump on the rows inside the $D$-dimensional Euclidean ball centered at $m_{AB} = \tfrac12(\mu_A + \mu_B)$ of radius $r_{AB} = \mathrm{RMS}_{x \in A \cup B}\Vert x - m_{AB}\Vert$ (excluding distant orthogonal clusters that would otherwise shadow a genuine valley, and applying only when rows from other blocks physically occupy that ball with at least $\min(|A|, |B|)$ rows so direct two-block separations are never overridden). When a larger block $A$ ($|A| > |B|$) acts as a central starburst hub — containing the global mean inside its own RMS radius ($\Vert\mu_A - \mu_{\mathrm{all}}\Vert^2 \le \mathrm{RMS}_A^2$) and incident to at least two unimodal spokes in the stalled contact forest — only the outward spoke $B$ is required to pass the ray and directed ball unimodality checks — provided spoke $B$ exhibits the exact 1D geometric signature of an outward-decaying heavy-tail ray along $\mathbf u_{\mathrm{out}} = (\mu_B - \mu_A)/\Vert\mu_B - \mu_A\Vert$, namely a positive outward third central moment $\sum_{x\in B}((x - \mu_B)\cdot\mathbf u_{\mathrm{out}})^3 > 0$ and strictly larger 1D radial variance than the hub $\mathrm{Var}_B(x\cdot\mathbf u_{\mathrm{out}}) > \mathrm{Var}_A(x\cdot\mathbf u_{\mathrm{out}})$ — preventing symmetric biological differentiation branches sharing a maturity cone from being collapsed into a progenitor hub. This test introduces zero tuning parameters, streams rows in bounded chunks with no dataset-size cutoff, and is invariant to translation, scaling, orthogonal rotation, and row or column permutation.

## What the rows themselves say

A graph alone does not tell whether two centres are far apart relative to the scatter around them, or whether they lie along a continuous direction of change. For a block with $a$ rows let $\mu_A$ and $S_A$ be the mean and the scatter matrix of its original rows. Unions follow from the parallel-axis theorem.

### The frame of a comparison

Every comparison takes place in the frame of a grouping $g=1,\dots,K$ of the blocks, with counts $n_g$, means $\mu_g$, volumes $V_g$ and contacts $Q_{gh}$.

*Reach.* A walk from group $g$ that lasts $T$ steps, on average over an exponential law, visits group $h$ with probability $G_{gh}(T)$,

$$
G(T)=\left(\mathrm{diag}(V)+T\,L_Q\right)^{-1}\mathrm{diag}(V),\qquad L_Q=\mathrm{diag}(Q\mathbf 1)-Q .
$$

$N_g(T)=1/\sum_hG_{gh}(T)^2/n_h$ rows share these visits. The walk goes on for as many steps as there are rows where it goes: $T_g$ is the least solution of $T=N_g(T)$ from $T=n_g$ on, and $G_{gh}=G_{gh}(T_g)$. Suppose that a group shares the contacts of $c$ of its rows with a much larger population. Then $N_g(T)=n_g(1+cT/n_g)^2$, and a solution near home exists for $c\le\frac14$ only. Below that the group is on its own, however many rows lie elsewhere. Above it the walk goes on until it has seen all that is connected.

The **origin** $o_g=\sum_hG_{gh}\mu_h$ is the mean place of what is in reach.

*Scale.* Draw a contact in proportion to $Q$ and a row at each end. Half the expected squared distance is

$$
s_0=\frac{\sum_gV_g\,\mathrm{tr}S_g/n_g+\tfrac12\sum_{gh}Q_{gh}\Vert\mu_g-\mu_h\Vert^2}{\sum_gV_g}.
$$

It is one prior row for every estimated variance. The scatter within the groups, $W_0=\sum_gS_g+s_0I/d$, has the effective rank $r=(\mathrm{tr}W_0)^2/\mathrm{tr}(W_0^2)$: the squared length of a Gaussian vector of this shape has the relative variance $2/r$.

*Motions.* The table $Y$ with rows $\sqrt{n_g}\,(\mu_g-\bar\mu)^T$ holds how the populations of this grouping vary among each other.

### Two centres, or one?

Write $\Delta=\mu_A-\mu_B$, $u_A=(\mathrm{tr}S_A+s_0)/a$, $u=u_A+u_B$ and $t=(\Vert\mu_A-o\Vert^2+\Vert\mu_B-o\Vert^2)/u$, where $o$ is the origin of the blocks of the pair, weighed by volume. For unrelated Gaussian centres whose difference has the variance $tu$, spread evenly over $r$ directions, the squared location affinity integrates to $(1+t)^{-r/2}$. Divide by its square root, and weigh by the information $I=\tfrac r2(t/(1+t))^2$ relative to one prior unit:

$$
S_{\text{centres}}=\log\frac I{1+I}+\frac r4\left[\log(1+t)-\frac{\Vert\Delta\Vert^2}u\right]-D_s-\xi .
$$

$D_s$ is the cost of unequal spreads and $\xi$ that of a displacement unlike all others, both below.

**A continuous surface** may take any displacement. Only the share $1/(1+e)$ of the current's energy is aligned with the step from one block to the other. A spread that is not resolved along the way has neutral support with odds $e$, the measured one $\exp(-D_s)$ otherwise. Averaging survival at the aligned rate over a unit exponential time gives

$$
S_{\text{surface}}=\log\frac{e+\exp(-D_s)}{1+e}-\log\left(1+\frac{\xi}{1+e}\right).
$$

The support is the better account, $S=\max(S_{\text{centres}},S_{\text{surface}})$.

**One long axis.** If $b+S<0$, one account is left: the two blocks are the ends of one elongated population. Let $\alpha$ be the probability that the line of centres is the single longest axis of the scatter of either block, averaged over their rows. It compares the scatter along the line with that of a typical direction and with the largest one, each without its first-order sampling bias. Multiply by the affinity $\theta$ of one mode along the line (below). Join if $\min(b,0)+\log\frac{\alpha\theta}{1-\alpha\theta}\ge0$.

### Unequal spreads

For spherical Gaussians of effective rank $r$ and variances $u,v$, the negative log affinity at equal means is $(r/2)\log\cosh(\tfrac12\log(u/v))$. Allow for the uncertainty of both measured scales:

$$
D(u_A,u_B)=\frac r2\min_{u,v>0}\left[\log\cosh\left(\tfrac12\log\frac uv\right)
+a\,\gamma(u_A/u)+b\,\gamma(u_B/v)\right],\qquad \gamma(t)=t-1-\log t.
$$

In log scales the objective is strictly convex. Its minimum is the root of a quadratic: with $z=(u-v)/(u+v)$, $p=u_A/[2b(u_A+u_B)]$, $q=u_B/[2a(u_A+u_B)]$ and $s=(u_A-u_B)/(u_A+u_B)$,

$$
z=\frac{2s}{1+p+q+\sqrt{(1+p+q)^2-4(p-q)s}} .
$$

The spread may also change steadily along the line of centres within one population. Then the mean slope of the log variance across the line lies between the slopes inside the two blocks, which their third moments give. Let $D_\parallel$ be the cost of what this trend leaves unexplained, and $\varsigma$ the share of the squared gradient of the spread that runs along the line, times $\theta$. Then

$$
D_s=-\log\left[\varsigma e^{-D_\parallel}+(1-\varsigma)e^{-D}\right].
$$

$\theta$ is the affinity of what separates the rows on the line beyond the reach of one mode. Cut them in two where the variance within both parts is least. The means then lie $\varrho$ from the cut. If the rows have one mode, the density falls away from the cut on the side without it. That half is a mixture of uniform laws from the cut on (Khintchine), with a variance of at least $\varrho^2/3$. The other half keeps that density up to the mode, and has the least variance with an atom there: $\varrho^2\kappa(1+3s)/(3(1+s)^3)$, with $\kappa$ the lighter over the heavier mass and $s=\sqrt{1-\kappa}$. Both bounds are attained. Only the squared distance beyond them counts, as a Gaussian affinity.

### A displacement unlike all others

For a pair with $m=ab/(a+b)$ let $c$ be the unit contrast with $Y^Tc=y=\sqrt m\,\Delta$. Remove it from $Y$ before estimating the variation that can explain the displacement: a displacement cannot predict itself. With

$$
W=S_A+S_B+\frac{2s_0}dI,\quad v=\frac{\mathrm{tr}W}{(a+b)r},\quad \alpha_0=\frac{(\mathrm{tr}W)^2}{d\,\mathrm{tr}(W^2)},\quad
C=(1-\alpha_0)\frac{Y^T(I-cc^T)Y}{K-1},\quad A=v\left(vI+C-\lambda_{\min}(C)I\right)^{-1},
$$

$\alpha_0$ is the share of the squared scatter along the identity. Only the rest can be explained by the motion of other centres. Under $vI$, $\mathbb E[y^TAy/v]=\mathrm{tr}A$. A line along which the blocks have less than their share of variance, $\mathrm{lack}=\max(0,1-\hat\Delta^TW\hat\Delta/((a+b)v))$, first makes up for that. With the excess $x=\max(0,(y^TAy/v-(a+b)\,\mathrm{lack})/\mathrm{tr}A-1)$ and the information $\tfrac12\mathrm{tr}(A^2)$, the profiled likelihoods of a common scale and of a scale $1+x$ of its own differ by

$$
\mathcal E=\frac{\alpha_0}2\mathrm{tr}(A^2)\left[(a+b+1)\log\left(1+\frac x{a+b+1}\right)-\log(1+x)\right],\qquad
\xi=\frac{\log\left(1+\exp\left(\mathcal E-\log\binom{a+b}a\right)\right)}m .
$$

The binomial is the code length of the assignment of the rows. A thin singular decomposition of $Y$ gives $\mathrm{tr}A$, $\mathrm{tr}(A^2)$ and $y^TAy$ in the span of the motions without a new inverse for each pair.

$C$ makes a displacement less surprising because groups that lie on a common surface move along it. A surface leaves directions free. With more groups than dimensions $C$ has full rank, and what it has in every direction alike is no surface. Only the rest, $C-\lambda_{\min}(C)I$, explains a displacement. If $C$ leaves any direction free, $\lambda_{\min}(C)=0$ and nothing changes. $A$ stays a diagonal matrix plus one of rank one, so the least eigenvalue is the root of one scalar equation. The distance of that root to the nearest entry is solved for, which keeps every difference exact at any scale.

**Pieces first.** Merging runs twice. In the first run the pieces of one coarse group meet, in the frame of the coarse groups. The displacement of two pieces of one group is orthogonal to all motions between groups, so nothing has to be removed from $Y$. The pieces themselves would make a poor frame: the sampling noise of many small blocks fills every direction and explains any displacement. In the second run what is left meets in its own frame.

### Order

Contract the blocks to a graph by summing contacts. Rank adjacent pairs by $W(A,B)^2/(V_A+V_B)$, the squared current per incident volume, and traverse the maximum spanning forest in that order. Join the first pair that satisfies the rule and update the graph. This forest limits redundant comparisons around cycles. It does **not** test every possible cut or every contact.

## Every group on its own

A group found among many others is judged on the scale of all of them. Its own populations may differ in directions that hardly matter for the whole table. So every group is taken as a table of its own: its own rows and scale, its own contacts from the same graph, proposals, frame and merging. This repeats inside the results until nothing splits. The cost is that of a second fit, since the parts of a table are smaller than the table.

What stays whole is a **part**: a population without a border inside. Two parts of one group of the first fit are different populations. They need not deserve different names.

## When do two parts deserve two names?

A border can be real and shallow: the states of one cell type, two batches of one population. Whether that is worth a name depends on how different everything else in the table is. For every group $g$ take the mean squared distance between its rows and those of each group, and the median $\tilde T_g^2$ of these over the rows in its reach $G$. Then take the median $T_g^2$ of the $\tilde T_h^2$ over the rows in reach. A group at the rim of its surroundings is far from all others, but they are not far from each other. Two parts $A,B$ of a group share a name while

$$
2\,\frac{\max(a,b)}{a+b}\,\Vert\mu_A-\mu_B\Vert^2\le\left(\frac{T_g}2\right)^2,
$$

with the squared errors of both means subtracted from the distance. For equal parts the centres are then closer than **half the typical distance** between two rows. A name must fit all of its rows. Seen from the centre of a small part, nearly all rows of the union lie at the distance of the other part. Seen from one of two equal parts, only half of them do. The closest pair of touching parts joins first and centres are updated exactly.

## Hierarchy and prediction

[The estimator](src/fissure/_core.py) orders the fitted leaves lexicographically by their count-weighted site centres. It then combines the pair with the largest $W(A,B)/\sqrt{V_A V_B}$ and updates the contacts and volumes. Once no contacts remain, it orders disconnected components by the increase in within-group scatter, $ab\Vert \mu_A-\mu_B\Vert^2/(a+b)$ (weighted Ward linkage). The four linkage columns are the two child IDs, **merge order** and number of leaves in the union. There is no distance scale or significance attached to the heights.

For $1\le k\le K_{\rm fit}$, `cut(k)` applies the first $K_{\rm fit}-k$ joins of `linkage_`. All merges below the fitted groups are kept as well. They form a binary forest whose leaves are the $M_{\rm cand}$ proposals. It is unwound from its roots, the least certain merge first: joins of parts under one name, by how much of the allowed distance they use, then merges by their margin $b+S$. For $K_{\rm fit}<k\le M_{\rm cand}$, `cut(k)` applies the first $M_{\rm cand}-k$ joins of the reversed sequence, so every cut is a strict nested refinement of `cut(k-1)` and of `labels_`. Requests above $M_{\rm cand}$ clamp there. The legacy statistic `n_certified_splits` counts the fitted leaves minus one; it does not count hypothesis tests. `n_merges_tested` counts the pairs evaluated.

For prediction, use the reference coordinates and the same neighbour count, but a new interpolation rule. The stored shell energy $s_i$ is the median squared-distance excess without the graph's global limit. For query $q$ let $d_i$ be the distance to neighbour $i$, $\rho_q$ the minimum, and $s_q$ its corresponding shell energy. The unnormalized vote is

$$
c_i\left(\frac{\rho_q}{d_i}\right)^2
\exp\left[-\frac12\left(\frac{d_i^2-\rho_q^2}{s_q}+\frac{(d_i^2-\rho_i^2)_+}{s_i}\right)\right].
$$

At zero distance the ratio is one on exact matches and zero elsewhere. Sum by fitted label and normalize. The novelty score is $\sqrt{\sum_i d_i^2/\sum_i(\rho_i^2+s_i)}$. A confidence is the maximum leaf vote, not a calibrated probability. `predict(..., n_clusters=k)` maps the winning leaf through the same tree as `cut(k)`; beyond $K_{\rm fit}$ it sums the votes over the finer groups. Where groups were fitted on their own, a leaf gets the share $w_g$ of its group times its vote inside the group. That is at most $w_g$, and one of the $k_g$ leaves gets at least $w_g/k_g$. `predict` therefore searches a group only while $w_g$ is not below the largest vote known so far or $\max_h w_h/k_h$. The label is the same as from all votes. `predict_proba` leaves out groups with $w_g<2^{-24}$, half the spacing of single-precision numbers next to one. A training row need not be its own nearest site after compression.

[The AnnData interface](src/fissure/tl.py) saves the fitted reference itself. A reader for older files reconstructs the previous ordering when the coordinates were not stored.

## Fixed numbers

FISSURE has no tuning knobs, but it is not free of numbers. These enter a decision.

| Number | Where | Origin |
|---|---|---|
| 3 | exchange $b$ | integral of the square-root bound; the bound is an assumption |
| $\tfrac14$, $\tfrac12$ | support of two centres | exponents of Gaussian affinities and of the information of a variance |
| 2 | exits | exact value for a level of any factor of a product |
| $\tfrac12$ | names | a choice: half the typical distance |
| $\tfrac12$ | proposals | a neighbour's side must predict better than the majority |
| 3, 12 | one mode | sharp bounds of Khintchine's representation |
| $2\log n$ | pilot neighbours | empty-ball probability $n^{-2}$ |
| 2, 9 | heavy tails | skewness and fourth moment of an exponential law |
| 2 | groups fitted again | a choice: at least a doubling of the resolution |

## Cost and numerical scope

* All fitting rows are used. Large inputs are read in tiles, with a packed sort key and then an integer order, an owner index and a label per observation (plus one compact `uint8`/`uint16` candidate label per observation when $M_{\rm cand}>K_{\rm fit}$, and the bounded site-level candidate labels and $(M_{\rm cand}-K_{\rm fit})\times 2$ join table when saving to AnnData). A dense floating-point input still costs $ND$ numbers. Sparse input uses CSR and densifies working tiles; conversion can also allocate memory. Streaming here means bounded work tables and repeated access to the input, not one pass over a non-seekable file.
* With $n$ sites the full neighbor search costs $O(n^2D)$. Above capacity, assigning $U$ distinct points to sites costs up to $O(UnD)$. Shared destinations take $O(nk^2)$ time and the graph takes $O(nk)$ space. An interval or line can have much wider neighborhoods than a high-dimensional cloud.
* For tall matrices, QR takes order $ND^2$ work in the usual regime where a tile has at least $D$ rows. Factoring the stacked triangular factor at each tile adds $O(D^3)$ per tile. For a short, wide matrix a rectangular SVD costs $O(N^2 D)$. Effective-rank reduction of wide inputs does not make a dense, very wide expression matrix inexpensive. For low-rank blocks ($r < d$), the model stores thin centered $r \times d$ factors rather than dense $d \times d$ matrices, bounding total scatter memory across the partition tree by $2Nd$ float64 entries (switching to dense $d \times d$ only once $r \ge d$).
* Spectral sweeps, coordinate moves and linear solves are data dependent. In particular, nearly degenerate modes may be slow; failure to converge is not a reason to report a different partition. Each successful contraction removes a block. Each connected pair solve uses sparse matrix products and a segment tree for contour areas. Fitting every group on its own reads each row once more per level of nesting. For $k_c$ disconnected components, Ward's final ordering can take $O(k_c^2D)$ time, with linear extra storage in $k_c$ apart from the component coordinates.
* A read-only memory-mapped float table on Linux is first arranged in page order in an unlinked temporary file of about its own size in `TMPDIR`, so that later passes read it sequentially. Without room for that file, FISSURE reads the caller's mapping directly, with the same result and more resident memory.
* Changing a row's position in the input does not change the intended measure. Translating the whole input and multiplying by a common positive scale cancel in the normalization. Multiplying the entire contact measure by a constant multiplies $M$ and $P$ by that constant and divides $R$ by it. Neither statement implies invariance to rescaling individual features. Lexicographic ties, finite precision and projected site selection can matter, including under rotations. Exact agreement on a set of devices or row permutations is an empirical result on that set.

The implementation uses finite tiling budgets for rows (32 MiB), tall QR (2 MiB) and accelerator scores (128 MiB). It chooses independent CPU tasks and tile widths for locality. A prefetch of about $p\sqrt p$ neighbors is an allocation estimate: if the fitted width is larger the search is repeated. No such tiling parameter selects or suppresses a population. In contrast, **the packed capacity can change a partition**, as can the empirical bandwidth, search objective, quadrature rule and the assumptions of the merge rule. They are part of the method. Zero tuning knobs does not mean a unique estimator follows from first principles.

## Completed held-out second look

When many ambient dimensions carry only isotropic noise, a genuine cluster boundary lying in a few biological or signal directions is drowned in the ambient $k$-NN graph and in the isotropic full-dimensional Bayes factor. Conversely, projecting onto an arbitrary low-dimensional subspace without a held-out gate risks chasing sampling noise or splitting smooth continua.

When the full-dimensional first look leaves a connected table unsplit ($K_{\mathrm{first}} = 1$, either at the top level or inside any settled sub-group), FISSURE performs a **completed held-out second look** (`src/fissure/_view.py`):

1. **Canonical Euclidean-invariant half split (`_halves`):** Sites are ordered canonically by strictly isometry-, scale-, shift-, column- and row-permutation-invariant radial and 1-hop reversible-graph fingerprints $(\|s_i - \mu\|^2 / \bar r^2,\; c_i,\; d_i,\; \bar r^2_{\mathcal N(i)},\; \bar d_{\mathcal N(i)},\; \bar c_{\mathcal N(i)})$ rounded to $10^{-9}$ against 1-ULP floating-point drift, and split deterministically via SplitMix64 into two disjoint halves $A, B$.
2. **Held-out subspace test (`Group.worth`):** On each half, the walk's pieces span candidate directions $U_A$; on the opposite half $B$, we measure whether neighbor means $\bar x_i$ align with $x_i$ along $U_A$ more strongly than isotropic shrinkage predicts,
   $$g_i = \frac{\langle U_A^\top x_i, U_A^\top \bar x_i \rangle - \hat\alpha \|U_A^\top x_i\|^2}{\mathrm{tr}(U_A^\top U_A)\, \bar r^2 / r},$$
   accepting the view only when $\bar g > 0$ and $\bar g^2 N_{\mathrm{eff}} > 2 \max(\widehat{\mathrm{Var}}(g), \sigma^2_{\mathrm{null}}) \log N_{\mathrm{eff}}$ (zero tuning knobs; automatically skipped on wide tables via 512-column slabbed Gram/surroundings without allocating $n \times d$ copies).
3. **Full-dimensional places with denoised view contacts (`Group.parts`, `Passage`, and view `HY` sweep):** Rows are projected into the settled-piece span leaving each row out of its own site center (`own * less`), clustered on the denoised view graph while retaining full-dimensional centroids, spreads, and innovation (`_Seen`), and verified back on the full-dimensional contact graph with a `Passage` geometric contact filter (`Passage.between`) plus an intact-block velocity-clock (`HY`) exit sweep run before greedy pairwise merges so unequal-variance orthogonal products collapse cleanly while true low-dimensional mixtures and rare subpopulations survive.

4. **Intra-component grain floor (`src/fissure/_parts.py`):** Within a connected component, recursive sub-groups pass sibling group summaries (`elsewhere`) into `grain(own, others)`, which sets a midpoint merge floor ($0.5$ times the weighted squared separation to sibling groups, sibling of the $0.25$ level factor) so fine second-look splits remain proportional to intra-component scale. As a fast enclosing-grain raw-piece pruning step, when all raw pieces of a single full-dimensional group already collapse into one block under `meet()` at that enclosing `grain()` floor, the completed-view pass is skipped before constructing its half-split or view graphs (an approximate pruning that matches the unpruned fit identically on all 26 real single-cell benchmark atlases, while trading 1/15 seeds on a synthetic 50D 5-rare 0.5% Gaussian mixture when raw pieces collapse before view projection). Disconnected components remain strictly direct-sum independent (`others = ()`).
   A table whose genes were each shuffled on their own is not a table without groups. If a few genes that are on in some cells and off in others carry most of the variance, their combinations are separate clouds, and FISSURE can report them: 2 of 15 shuffles of a mouse cortex table without scaled genes are split, and none with scaled genes. In v0.28.0 the look also tried the principal axes that vary more than noise, whether or not the graph fell into pieces. That found more of the groups that lie close to a large one, but it also saw these clouds, in 13 of 15 shuffles, and it was removed.
5. **Boundary-row ballot on packed megascale fits (`csrc/ballot.hpp`):** When Voronoi packing collapses many rows onto a single site ($N > 65{,}536$) and a site touches neighbors from more than one final group, each row on a mixed boundary site votes among its $k$ nearest sites using the inductive kernel weight while leaving itself out of its own site mean (scaling its own-site distance by $m/(m-1)$ and mass by $m-1$) and adopts the nearest site carrying the winning group, updating final leaf masses (`_leaf_mass_`) and hierarchy summaries to exact post-ballot row counts. If all rows of a proposed group would leave it, they stay.

## What a benchmark cannot prove

**A column permutation need not remove a population.** Let the first coordinate have distribution $(1-f)\mathcal N(0,1)+f\mathcal N(\delta,1)$, independent of all other coordinates, which are independent standard normals. This is both a two-component mixture with a shift on one axis and a product of one-dimensional marginals. Even after conditioning on the number of shifted rows and assigning their positions uniformly, independent row permutations of the columns preserve the joint law. An algorithm that reports two groups with probability $p$ on these data does so with the same probability after this shuffle. Thus one cannot require universal one-group behavior after a column shuffle **and** detection of all separated mixtures. A marginal that retains multiple modes after shuffling principal components is not the same negative control as a gene shuffle before estimating components. This argument does not establish the cause of any particular empirical split.

**A single annotation need not describe one statistical population.** Giving two distinct clouds the same annotation does not change their coordinates. An unsupervised fit cannot distinguish that annotation from two labels on the identical matrix. Failure on a single-label check must still be reported. Testing whether variation recurs on held-out features can distinguish some reproducible structure from random splits, but cannot prove that it is biological or that a proposed subtype is correct.

**Perfect power and zero false positives at all signal strengths are incompatible.** If $m$ observations from a unit Gaussian move by a vector of length $s$, the divergence from the null with their membership known is $ms^2/2$. Averaging over unknown membership cannot increase it, by convexity. Pinsker's inequality bounds the difference in the probability of any reported event by $s\sqrt m/2$, a bound that tends to zero with $s$. More strongly, for any fixed finite sample and nonsingular Gaussian noise the shifted and unshifted laws are mutually absolutely continuous. An event with zero probability under one also has zero probability under the other. These facts concern universal guarantees, not the attainable score on a finite test suite.

**A hard partition is not a smooth curve.** For fixed labels and finite $N$, there are only finitely many partitions and hence finitely many attainable F1 scores. A continuous function of a real-valued separation with this range must be constant on a connected interval. A nontrivial method must make discrete transitions. Neither this fact nor the preceding bound explains away a decrease as the signal grows. Measure reversals on matched draws, show raw scores as well as threshold crossings, and separate the effects of changing prevalence and separation.

**Separation can help on average without helping every draw.** Fix the planted rows and their reference labels. Write $T(X)$ for an unsupervised method’s recovery score, or the indicator of recovery. Let $X$ have a nonsingular Gaussian noise law. For a fixed matrix $V$ that shifts just the planted rows, suppose neither direction of the shift can ever hurt:

$$
T(X+V)\ge T(X),\qquad T(X-V)\ge T(X)\quad\text{almost surely}.
$$

The law of $X+V$ has the same null sets as the law of $X$. Applying the second comparison at $X+V$ therefore gives $T(X)\ge T(X+V)$. The scores must be equal almost surely. This argument works for any increment between two nonzero separations as well. Thus a method that improves the mean cannot guarantee no decreases on every coupled draw in both directions.

**Increasing prevalence can also reverse a detection.** Suppose there is positive probability of recovering exactly two groups, one a particular planted set of $m$ rows, under a nonsingular Gaussian shift. By absolute continuity, that same partition has positive probability under zero shift and equal widths. Now the input stays fixed when we change only the reference labels.

Enlarge the planted set to include $2m$ rows, with $2m\le N/2$. Its best F1 against the old two groups becomes

$$
\max\{2/3,\,2m/(N+m)\}=2/3.
$$

Its assigned F1 is no larger. Even reaching 0.75 can therefore reverse for nested sets. This event might be extremely unlikely. Neither proof predicts how often scores will fall in a finite experiment.

## Background and checks

* [Delvenne, Yaliraki & Barahona (2010)](https://doi.org/10.1073/pnas.0903215107) relate Markov stability and modularity. [Waltman & van Eck (2013)](https://doi.org/10.1140/epjb/e2013-40829-0) describe smart local moving. These motivate the search, not the profile comparison.
* [Ward (1963)](https://doi.org/10.1080/01621459.1963.10500845) gives the within-group variance criterion for hierarchical clustering. Here it orders disconnected components after the partition is fixed.
* [Information tests](tests/test_information.py) enumerate the joint step law at each cut and construct the projected spectral operator directly.
* [Diffusion tests](tests/test_diffusion.py) compare the sparse voltage and contour equations with explicit grounded solutions, including a bridge whose conductance no longer changes the rounded diagonal. [Contrast tests](tests/test_contrast.py) compare the thin formulas with dense inverses, explicit covariance perturbations and numerical scale fits. [Reference tests](tests/test_reference.py) cover support conservation, nearest-site ties, extreme units, sparse matrices and saved coordinates.

## Multi-scale projected diffusion clock, stateless local-shell transfer, and provenance (v0.23.0)

1. **Interval-order-statistic projected diffusion clock (`fit()`):** On heteroscedastic mixtures whose tight and diffuse components differ by orders of magnitude in local empty-ball width, plain squared distances collapse tight clusters or merge remote groups during `grain()`. `projected_clock` (`csrc/clock.hpp`, mirrored in `src/fissure/_scope.py`) inspects the exact empirical order-statistic interval across each site's pilot neighborhood to assign a non-negative projected clock coordinate $\tau_i \ge 0$ whenever the data exhibit genuinely distinct local density scales, augmenting squared contact distances continuously by $|\tau_i - \tau_j|$ via certified incremental prefix reordering (`fissure_reorder` in `csrc/api_graph.inc`). On large landmarked tables ($N > 65{,}536$), `landmark_clock` and `quadrature` (`csrc/rows.hpp`, mirrored in `src/fissure/_support.py`) evaluate unique clock levels in ascending order using $O(1)$ scratch per query and double-precision survey leverage for exact rotation invariance. Single-scale datasets take a zero-overhead fast path ($\tau \equiv 0$).
2. **Stateless within-cluster local-shell transfer (`predict()` / `predict_proba()`):** For any requested reference partition $\mathcal{P}$ (including default `labels_` and arbitrary `cut(k)` cuts), `_partition_state` (`src/fissure/_native/_core.py`, mirrored in `src/fissure/_core.py`) computes within-cluster local scales $(\rho_{i,g}, \tau^2_{i,g})$ strictly inside each cluster $g$ without mutating fitted global arrays, regularizing collapsed discrete shells continuously by the intrinsic subspace-rank Poisson-ball median shell factor $c_g = ((k_g + 1)/2)^{2 / r_g} - 1$ where $r_g$ is the scale- and zero-padding-invariant numerical rank of cluster $g$'s centered sites. Queries evaluate each candidate cluster $g$ over its full $k_g = \min(k_{\mathrm{ref}}, |g|)$ within-cluster neighbors for both posterior probabilities and posterior-expected novelty $\nu(q) = \sum_g P(g \mid q)\,\nu_g(q)$, pruning provably negligible clusters in one compiled C++20 `GroupedIndex` (`csrc/grouped.hpp`, persistent per-partition packed binary32 panels with cluster-outer active-query compaction and exact per-subball triangle-inequality bounds) at `margin = 0` (`1e-12` tie guard) for `predict()` and at the IEEE-754 float64 half-ULP threshold $\ln K - \ln(\tfrac{1}{2}\varepsilon_{\mathrm{mach}})$ for `predict_proba()` (`0` label flips, `<= 1e-15` probability parity, and `<= 2.22e-15` novelty parity vs brute-force all-$K$ evaluation, with `1t == Tt` bit-exact determinism).
3. **Reactive Merkle stack provenance (`fissure.tl.fissure`):** `csrc/provenance.hpp` (`extern "C" fissure_row_hash`) and `src/fissure/_provenance.py` compute deterministic row-canonical SHA-256 digests across dense arrays and all 8 SciPy sparse/`sparray` formats in `< 5 ms`, stamping `adata.uns[key_added]["provenance"]` and `adata.uns[key_added]["provenance_sha256"]` (default `adata.uns["fissure"]["provenance"]`) on `fissure.tl.fissure()`.

## Subexponential Radial Tail Law in `U1d`

When a majority hub ($n_h > n_{\text{out}}$) has positive outward skewness along the inter-cluster axis $\hat{u}_{\mathrm{out}}$, `U1d` detects a single subexponential heavy-tailed distribution whose outer tail was peeled off as an apparent spoke using only the exact fourth-order central moments already accumulated for the hub ($h$) and spoke ($s$). The law fires when the hub lies strictly past the textbook $\mathrm{Exp}(1)$ skewness–kurtosis boundary ($\gamma_{1,h} > 2$ and $\beta_{2,h} > 9$) and appending the spoke strictly increases Pearson's (1916) two-point excess $\beta_2 - \gamma_1^2$ of the union $h \cup s$ (computed algebraically in $O(1)$ via the parallel-axis theorem). A spoke of three or more rows also has to vary more than the hub along the axis and to have positive outward skewness, as an outer tail does. One or two rows have no skewness, and their spread is a single number that is small whenever two far rows happen to be equally far. Their shape can't speak against a tail, so only the hub and the union are asked. Appending a genuinely distinct compact cluster drives the union toward a two-point Bernoulli mixture ($\beta_2 - \gamma_1^2 \to 1$, strictly decreasing the excess), whereas appending the outer tail of a subexponential cloud increases it.

## Precomputed Sparse Graph Embedding (`fit_graph`)

Given a non-negative sparse affinity matrix $A$ (such as BBKNN or multimodal WNN connectivities), FISSURE symmetrizes $A_s = \tfrac{1}{2}(A + A^T)$, removes self-loops, decomposes into connected components, and computes the top nontrivial eigenvectors of the symmetric normalized adjacency $S = D^{-1/2} A_s D^{-1/2}$ on each component. Modes whose eigenvalue exceeds the Alon–Boppana spectral bulk edge $\lambda_{\mathrm{bulk}} = 2\sqrt{\bar{k} - 1}/\bar{k}$ (where $\bar{k}$ is the component's mean degree) are scaled by the bounded 2-step Coifman–Lafon diffusion weight $\lambda_j^2$ (up to 50 modes) and mapped via $D^{-1/2}$ into coordinates fed directly to FISSURE's core. A homogeneous graph whose nontrivial spectrum lies inside the expander bulk yields $K = 1$.

In these coordinates a group can fall into pieces although its edges give no reason for it: with one mode, the coordinate of a vertex depends on how many edges it has to other groups, a small whole number, so that the vertices with none, one or two such edges lie apart. The groups found are therefore compared once more by the edges themselves (`supported`). For two groups $A$, $B$ with $m_{rs}$ edge ends from $r$ to $s$, $m_r=\sum_s m_{rs}$ and $m=\sum_r m_r$, the log-likelihood that two groups gain over one, given all degrees, is $\tfrac{1}{2}\sum_{rs} m_{rs}\log(m_{rs}m/m_r m_s)$ (Karrer & Newman 2011). Writing down which of the $n_A+n_B$ vertices are in which group costs $\log\binom{n_A+n_B}{n_A}$. The two stay apart if the gain is at least the cost; otherwise the pair with the least support is joined first. Weights are divided by $\sum w^2/\sum w$, the mean weight that the end of an edge sees, so that their scale does not matter. This has no constant of its own. Random graphs with two to eight blocks, which were often reported in more pieces, now give their blocks, and groups in BBKNN and WNN graphs stay as they were.

The hierarchy joins the two groups with the most edge weight per pair of vertices first, and groups without edges last. Only pairs with edges are held in memory.

A $k$-nearest-neighbor graph of one cloud in about two to ten dimensions is not such a graph: its smooth modes lie above the bulk edge although no groups cause them. In our tests on single clouds of this kind, `fit_graph` split about one graph in three, whereas `fit` on the coordinates of the same clouds splits none. Twelve other diffusion weights and normalizations did not remove this. Where coordinates exist, prefer `fit`; use `fit_graph` when the graph itself is the data, as with BBKNN or WNN.
