# How FISSURE 0.11 infers a partition

FISSURE asks whether a narrow band of contacts separates two populations or lies inside one continuous population. It compares **how much can cross the band** with **how long it takes to forget which side a point came from**. Two well-mixed clouds joined by a few links can have the same crossing rate as a thin tube. In the tube, points far from the cut also take a long time to reach it. The comparison uses that difference.

1. Build a reversible graph in the input coordinates. Each site represents an observed mass, not a uniform sample of rows.
2. Search for connected pieces. This stage proposes boundaries; it does not decide that a population exists.
3. Compare adjacent pieces using the same equation at every size. Merge one pair, update its contacts and repeat. No reference labels, requested group count or validation split enters the fit.
4. Order the remaining groups into a hierarchy and retain the recorded sub-canonical merges for finer cuts. A new query does not change the fit.

## The decision in one line

For an adjacent pair, let $M$ be the reduced mass, $R$ the effective resistance, $P$ the perimeter per transported unit, $J$ the time correction for unequal steps, and $B$ the relative support for a common population. **Merge if**

$$
3 J R P^2 B \;\ge\; M.
$$

The left side is large if transport takes a long time even after allowing for a narrow cut, or if the observations on both sides look alike. A narrow cut alone is not enough to separate a group. This is a dimensionless model comparison, **not** a p-value. The diffusion identities below are exact; the reference process, the local search and the profile model are choices. In particular, calibration on examples does not give a false-positive guarantee on all distributions.

## The empirical measure

Write $N$ for the row count, $D$ for the input dimension, $d$ for the numerical affine rank and $n$ for the number of graph sites. One row is one observation. Repeated coordinates have one address with their full count. The only fit on a single support location has one group.

[The row index](src/fissure/_support.py) subtracts the midpoint of each column's range, divides all columns by **one** maximum absolute deviation and then centers the matrix. This avoids both implicit feature scaling and the loss of small distances to a common offset. A constant table uses a unit divisor. The sum of the normalized binary64 inputs is exact before the final division: split mantissas into two 30-bit parts, count in signed integers by exponent, then combine in arbitrary precision. Sort on squared radius, then the full row. Packed prefixes only expedite sorting; resolve ties by the actual values.

If $X$ is the centered matrix, repeated QR reductions preserve $X^T X$ without forming that product. Use the singular values of the final rectangular factor, or the original short, wide matrix. Keep $s_i>\epsilon\min(N,D)s_1$, where $\epsilon$ is the binary64 machine precision. This is a rank convention on the reduced problem, not a choice of explained variance. Neighbors use the original normalized coordinates. The statistical comparison uses all retained directions. The representation supplied by the caller still matters.

### When the graph cannot address every location

A packed unsigned 16-bit neighbor address has $C=65{,}536$ values. This is a memory choice, **not a statistical resolution**. Up to that many distinct points, every point has its own site. Above it, FISSURE approximates the support as follows.

* Put $h=\lfloor\sqrt C\rfloor$ seeds at the mid-quantiles of the ordered distinct locations. This balances the two levels at roughly $h$ locations per seed. Associate every other location with its nearest seed.
* For the remaining locations, let $g(i)$ be the seed, $l_i$ the squared distance to it, $n_g$ the number in cell $g$, and $G$ the number of nonempty cells. The projection onto cell intercepts has diagonal $1/n_{g(i)}$ and rank $G$. The residual squared-distance column is orthogonal to those intercepts. Give each nonzero projector unit total mass:

$$
w_i=\frac{1}{G n_{g(i)}}+
\frac{(l_i-\bar l_{g(i)})^2}{\sum_j(l_j-\bar l_{g(j)})^2}.
$$

* Omit the second term when its column is zero. Choose $t$ so that $\sum_i t w_i/(1+t w_i)=C-h$. The sum is increasing and concave. Newton iteration from the tangent at zero approaches the root from below. Integrate the resulting masses at half-integers in the cumulative order. Weights below one prevent duplicate seats. This is deterministic quadrature; the approximate radii and weights alone use binary32.
* Assign **each** location to its closest chosen site. Replace each site by the mean of all its original rows and retain the original assignment. Canonically order the means. Keep a site ID per row; use all raw observations in later block statistics. There is no second assignment after moving the sites.

The approximation can mix two populations in one cell. No subsequent merge can undo that loss. A rare population need not get a site. Tests just below and above $C$ are useful, but cannot prove invariance to the capacity.

[Neighbor search](src/fissure/_knn.py) ranks by direct squared distance (and in `contacts()`, averages Wilkinson-indistinguishable boundary tie shells deterministically via exact comonotone coupling with zero hashing or randomness; public queries break exact ties by reference index). The CPU heap searches all sites. For repeated one-site assignments, it uses a spatial ordering and coordinate boxes. For a query $x$ and a box $[l,u]$,

$$
\sum_j\max(l_j-x_j,x_j-u_j,0)^2 \le \Vert x-y\Vert^2\quad (y\in[l,u]).
$$

The same feature order and monotone, nonnegative arithmetic preserve this lower bound. One actual site per box supplies upper bounds. Prune only on strict inequality: an equally near site may have a lower index. CUDA uses batched binary64 products, reorders a shortlist by direct distances and checks the gap to the next site against a forward-error estimate. It re-ranks an ambiguous row against the full reference with the CPU heap. These are ways to compute a neighborhood, not separate clustering models.

## What counts as contact

[The graph](src/fissure/_graph.py) uses Euclidean radii $r_{ij}$, with $j$ indexing neighbor order in this paragraph. First partition the mutual pilot contact graph into maximal 2-vertex-connected (biconnected) blocks (`_scope.py`), and within each block of size $n_b$ fit a local inverse dimension at $p=\min(n_b-1,\lceil 2\log n_b\rceil)$. For uniform points in a ball of intrinsic dimension $d_{\ast}$, $\log(R/r)$ is exponential with mean $1/d_{\ast}$. Average $\log(r_{ip}/r_{ij})$ over sites in the block and ranks $j<p$. Constrain the estimate to $[1/d,1]$; use $1/d$ if there is no interior rank. As the pilot covers the support, replace the same fraction $p/(n_b-1)$ of the estimate by $1/d$. Call the result $\eta$.

The pilot mass $k_0=2\log n$ sets the empty-ball probability $e^{-k_0}=n^{-2}$ in a homogeneous Poisson model. A union bound over $n$ such balls gives $1/n$. This motivates the mass, not a connectivity theorem. Equate relative variance $k_0/k$ to a first-order boundary term $(k/n)^\eta$. This gives

$$
b=\min\left(n-1,\ k_0(n/k_0)^{\eta/(1+\eta)}\right),\qquad k=\lceil b\rceil.
$$

Let $x_i$ be the sites, $c_i$ their counts, $p_i=c_i/N$, $\delta_i=x_i-x_{i1}$ the displacement to the nearest other site and $\rho_i=\Vert \delta_i\Vert$. The heat kernel compares the excess squared distance over $\rho_i^2$. Its local scale is the median excess, limited by what a single occupied step can resolve.

To compute that limit, take the midpoint $m$ of two independent draws from the centered site measure with covariance $\Sigma$. The difference of squared distances to $m$ is $\Delta_i-2\delta_i^T m$, where $\Delta_i=\Vert x_i\Vert^2-\Vert x_{i1}\Vert^2$. Since $\mathrm{Cov}(m)=\Sigma/2$, its second moment is $\Delta_i^2+2\delta_i^T\Sigma\delta_i$. In a unit ball the minimum enclosed volume of $n-1$ independent points has the $\mathrm{Beta}(1,n-1)$ law. Its $2\eta$ moment gives the expected squared nearest radius. Use its reciprocal $G$ only for the extrapolated fraction of the ball:

$$
G=\frac{\Gamma(n+2\eta)}{\Gamma(n)\Gamma(1+2\eta)},\quad q=\frac b{n-1},\quad
L^2=\sum_i p_i\left[q\rho_i^4+(1-q)G(\Delta_i^2+2\delta_i^T\Sigma\delta_i)\right].
$$

This interpolation is a geometric bandwidth model. $L$ has units of squared distance. Set $s_i=\min(L,\mathrm{median}_j(r_{ij}^2-\rho_i^2))$ and use the closed neighborhood

$$
H_{ii}=1,\qquad H_{ij}=\exp[-(\Vert x_i-x_j\Vert^2-\rho_i^2)/(2s_i)]
$$

on the selected neighbors and zero elsewhere. At zero scale only minima survive. The symmetric contact measure on the union of the two directed lists is

$$
W_{ij}=\tfrac12(c_i+c_j)\langle H_i,H_j\rangle ,\qquad W_{ii}=0.
$$

The arithmetic mean symmetrizes the two source masses; the dot product counts shared destinations with heat weights. Disconnected components have no contact to test. A zero in finite precision can therefore matter.

Let $V_i=\mathbb E[\Vert x_i-x_j\Vert^2\mid i]$ under a step of this walk. Divide $V_i$ by its mean over the positive sites, assigning unit length squared when there is no length information. Call this normalized value $v_i$. With $l_{ij}^2=(v_i+v_j)/2$, the energy conductance is $E_{ij}=W_{ij}/l_{ij}^2$ and the perimeter weight is $T_{ij}=W_{ij}/l_{ij}$. They discretize squared and absolute gradients, respectively.

The time correction accounts for seeing long jumps more often when time advances by squared displacement. For each active site $i$ with elapsed squared displacement $e_i=\sum_j W_{ij}\Vert x_i-x_j\Vert^2>0$ and local mean $V_i=\mathbb E[\Vert x_i-x_j\Vert^2\mid i]$, its length-biased jump duration is $r_i=\mathbb E[\Vert x_i-x_j\Vert^4\mid i]/V_i^2\ge 1$. FISSURE takes the exact tie-invariant $e_i$-weighted median across active sites:

$$
J=\mathrm{wmedian}_{e_i}(r_i).
$$

A zero-length site contributes no time; the clock is one when all lengths vanish. Using the $e_i$-weighted median rather than the arithmetic mean prevents a sparse $1\%$ starburst tip from inflating the global merge clock while preserving exact shift, rotation, scale, and permutation invariance.

## Which boundaries are considered

[The search](src/fissure/_propose.py) starts with one-step Markov stability, also called modularity. Write $D_i=\sum_j W_{ij}$, $V_A=\sum_{i\in A}D_i$ and $V=\sum_i D_i$. A move of site $i$ into block $A$ after removing it from its old block scores $V W(i,A)-D_i V_A$. A new singleton scores zero. Compare scores by differences and accept only positive gains. The move order starts at low degree. Refine inside each parent, contract the pieces and polish again on expansion. A split into $A,B$ has positive gain when $V_A V_B>V W(A,B)$. A sweep of a relaxed eigenvector proposes such cuts. Repeat until neither pass changes the partition.

Modularity alone can miss small communities. For a parent with volume $U$, let $r$ be the probability that the walk stays in it. For a proposed child, let $X$ be its indicator and $p=\mathbb E X$ under the parent's stationary mass. Let $Y$ indicate that the step stayed. Then

$$
A=\mathrm{Var}(\mathbb E[X\mid Y])
=\frac{\mathrm{Cov}(X,Y)^2}{r(1-r)}.
$$

For constant $Y$, $A=0$. Write $q=1-p$ and $\delta=\mathrm{Cov}(X,Y)$. The two children start retained steps with probabilities $a=pr+\delta$ and $b=qr-\delta$. By reversibility the directed probability of a crossing in either direction is $c=W(A_1,A_2)/U$.

Count variation predicted by the return once. Reward the remaining variance by the retained fraction of the binary entropy $H(p)$. Charge a crossing one visit plus the surprise of the parent address, $L=1+\log(V/U)$. The **proposal objective** is

$$
A+(pq-A)\,rH(p)-Lc.
$$

The exact same objective runs both below and above the packed-site capacity $C$; no compression-weighted term couples the proposal search to site averaging. Every proposed split competes under the same rule.

<details>
<summary>Where the spectral order comes from</summary>

Let $u_i$ be the probability of staying in the parent from site $i$, $h_i=\sqrt{D_i/U}$ and $z_i=h_i(X_i-p)/\sqrt{pq}$. Then $z$ has unit length and is perpendicular to $h$. Dividing the objective by $pq$, the crossing term becomes the quadratic form of the induced Laplacian normalized by the original degrees, multiplied by $-L$.

For the ordering only, replace the entropy by its upper bound $\log 2$. The explained variance contributes a rank-one term. After dividing by $L$, its vector is

$$
v_i=h_i(u_i-r)\sqrt{\frac{1-r\log 2}{L r(1-r)}}.
$$

Take $v=0$ for constant return. Subtract $vv^T$ from the normalized Laplacian and give the constant direction eigenvalue two. The lowest eigenvector divided by $\sqrt{D_i}$ gives the order.

</details>

Evaluate every threshold in that order using the **unrelaxed** objective, including the observed crossings and the actual child sizes. Recurse on the best positive split, separating disconnected pieces first. This is a deterministic local search, not a global optimum. A population that is inseparable in the proposals cannot later be recovered by merging them.

Only the discrete modularity search rounds contacts upwards in units of $V/2^{52}$. Each weight stays positive and summed volumes remain exactly representable as integers. The gain comparison cannot accept both directions of a floating-point tie. All other operations, including the next comparison, use the original contacts.

## A diffusion comparison at one boundary

Contract the proposals to a graph by summing contacts, including internal ones. Rank adjacent pairs by $W(A,B)^2/(V_A+V_B)$, the squared current per incident volume. Traverse the maximum spanning forest in that order. Merge the first pair that satisfies the decision above and update the graph. Stop when a complete traversal accepts no merge. Retain an old comparison only if neither endpoint changed. This forest limits redundant comparisons around cycles. It does **not** test every possible cut or every non-tree contact.

For the current pair, restrict the graph to its union and **recompute** the local degrees $D$ and side volumes $V_A,V_B$. Set

$$
M=(1/V_A+1/V_B)^{-1},\quad g_i=D_i\begin{cases}1/V_A&i\in A,\\-1/V_B&i\in B.\end{cases}
$$

The vector $g$ injects one unit on one side and removes one on the other. With $L_E=\mathrm{diag}(E\mathbf1)-E$, solve $L_Eu=g$ up to a constant. The effective resistance is $R=g^Tu$. For $f=\sqrt M\,D^{-1}g$, where $D$ now denotes the diagonal matrix, $f$ is centered and has unit norm in the $D$ inner product. The total memory of the side indicator is

$$
\tau=\int_0^\infty\langle f,\exp(-tD^{-1}L_E)f\rangle_D\,dt=MR.
$$

To see this, expand in the orthonormal eigenvectors of $D^{-1/2}L_E D^{-1/2}$. The zero mode vanishes. Each remaining mode integrates to its inverse eigenvalue. In a smooth reference medium, model the loss of memory across perimeter $P$ by an upper envelope $(P/M)\sqrt t$, the displacement scale of diffusion. Nonnegative memory and integration give

$$
\tau\ge\int_0^{(M/P)^2}(1-(P/M)\sqrt t)\,dt=\frac{M^2}{3P^2}.
$$

This explains the three in the comparison. The square-root bound is a **reference assumption**, not a theorem for arbitrary finite graphs. FISSURE estimates the effective perimeter from the voltage field, rescales time by $J$ and uses the relative profile support $B$ described below. Without these adjustments the comparison is simply $3 R P^2\ge M$.

### Stable resistance and perimeter

Let $c$ indicate the left side, $a=L_E c$, and $C=c^T L_E c$. The cross-cut conductance $C$ may be smaller than the machine precision of a node's total degree. Sum it directly across the cut. Eliminating the jump along $c$ from the linear system gives

$$
(L_E-aa^T/C)z=g-a/C,\qquad CR=1+C(g-a/C)^Tz.
$$

Indeed, $u=z+c(1-a^Tz)/C$ has the required current. Solve in degree-scaled coordinates, projecting out both side constants, using conjugate gradients until the residual norm falls below $\sqrt\epsilon$ times its initial value. The code stores $Cu$ and $CR-1$. The latter is the extra energy beyond an ideal step, never a subtraction of nearly equal resistances.

Order the sites by voltage. For each distinct level, put $F=-\sum_{i\text{ below}} g_i$. Let $M_h$ be the reduced mass of its two sides and $A_h$ the sum of perimeter weights across the level. Its squared correlation with the original side indicator is $\rho_h^2=F^2M/M_h$. The coarea identity gives $\int F\,du=R$: integrate the signed current across all levels. Thus $\bar F=\int F^2\,du/R$ is the mean crossing fraction when the measure is dissipated power. Both voltage and resistance may be multiplied by $C$ in this ratio.

FISSURE discounts a small contour twice: once by the fraction of the imposed current that it carries and once by its alignment with the proposed side. Set

$$
P=\frac{1}{\bar F}\min_h\frac{A_h}{(F\rho_h)^2}.
$$

Include the original cut with both factors equal to one. Ignore zero-width steps; zero alignment has infinite cost. A segment tree adds each edge's weight to all the levels it crosses, without differences of large prefix sums. The alignment and the transported-charge correction specify **which** perimeter represents this pair. They are not consequences of the eigenvector identity.

## How much support is there for a common population?

A graph alone does not tell us whether two centers are far apart relative to the local scatter, or whether they lie along a continuous direction of change. [The profile calculation](src/fissure/_stats.py) estimates both from the observations. It uses the same model for every contact. The final formula for $B$ appears at the end of this section.

### What stays fixed

Let $K$ be the original number of proposals. For each proposal, compute its count $n_i$, mean $\mu_i$ and unnormalized scatter $S_i$ from the original rows. For a union of two blocks of counts $a,b$, add their scatters and the matrix $ab(\mu_A-\mu_B)(\mu_A-\mu_B)^T/(a+b)$. This is the usual identity for pooling centered sums of squares. Keep the following background fixed as the blocks merge.

Write $Q$ for the contact graph on the proposals, $D=\mathrm{diag}(Q\mathbf1)$ and $\pi=D\mathbf1/\sum_{ij}Q_{ij}$. Draw a directed contact in proportion to $Q$ and independently draw an observation at each endpoint. Half the expected squared distance is

$$
s_0=\sum_i\pi_i\frac{\mathrm{tr}S_i}{n_i}
+\frac{\sum_{ij}Q_{ij}\Vert \mu_i-\mu_j\Vert^2}{2\sum_{ij}Q_{ij}}.
$$

Thus a distant group does not inflate the prior radius simply by translating away from all its neighbors. Add one prior residual to the within-block scatter and define its shape and participation rank:

$$
W_0=\sum_i S_i+s_0 I/d,\qquad S=W_0/\mathrm{tr}W_0,\qquad r=1/\mathrm{tr}(S^2).
$$

For a Gaussian vector with shape $S$, the squared length has mean one and variance $2/r$. The effective rank matches those two moments. Let $\lambda$ be the spectrum of the full centered scatter with $s_0/d$ added to each eigenvalue, normalized to sum to one. Let $Y$ have rows $\sqrt{n_i}\mu_i^T$ with the weighted intercept removed. Its row space has at most $K-1$ dimensions.

### How much of the radial variation is unresolved?

Whiten the within-block residuals by the covariance model

$$
W_0/N + Y^T Y/(K-1).
$$

The two denominators express a within-row scale and a scale per center contrast. In the coordinates of the Cholesky factor of $W_0$, let $s_j$ be the singular values of the whitened center table, padded by zeros. Divide the rotated residual coordinates by $\sqrt{1/N+s_j^2/(K-1)}$. This avoids subtracting two large covariance estimates. Define the residual dimension $\nu=\sum_j(1+s_j^2)^{-1}$ from the relative within and total **scatters**.

Consider a proposal with $m$ rows in these whitened coordinates. Put $h=m-1$, let $q_i$ be the squared residual lengths and $T$ the scatter normalized by its trace. Under the reference of centered, independent Gaussian rows with a fixed scatter, the remaining row orientation is uniform in the mean-zero space of dimension $h$. The observed concentration $Z$ and its conditional expectation are

$$
Z=\frac{m\sum_i q_i^2}{(\sum_i q_i)^2},\qquad
\bar Z=\frac{h}{h+2}\left[1+2\mathrm{tr}(T^2)\right].
$$

Here is the conditional variance used in the fit. Put the nonzero eigenvalues of $T$ on the diagonal of an $h$ by $h$ matrix, complete with zeros, and subtract $I/h$ to obtain $A$. Write $t=\mathrm{tr}(A^2)$ and $u=\mathrm{tr}(A^4)$. Then for $h>2$,

$$
\mathrm{Var}(Z)=
\frac{8(h-2)\{(h^2+6h+12)t^2+2h(h+2)u\}}
{(h+2)^2(h+4)(h+6)}.
$$

For $h=1,2$ the sum is invariant to row rotation. An exactly zero scatter contributes no log excess or variance.

<details>
<summary>Derivation from two rows of a regular simplex</summary>

The projections of the $m$ coordinate vectors onto the mean-zero subspace have length $\sqrt{h/m}$. Their unit directions $v_i$ have mutual inner product $-1/h$ and $\sum_i v_i v_i^T=(m/h)I$. With $a_i=v_i^T A v_i$ the trace term cancels, giving $Z=1+(h^2/m)\sum_i a_i^2$.

For $v$ uniform on the unit sphere, put $a=v^TAv$. Writing a standard Gaussian as its independent length and direction gives the even moments by pairing the Gaussian factors and dividing by $h(h+2)\cdots$:

$$
U=\mathbb E a^2=\frac{2t}{h(h+2)},\quad
F=\mathbb E a^4=\frac{12(t^2+4u)}{h(h+2)(h+4)(h+6)},\quad
G=\mathbb E[a^2 v^T A^2 v]=\frac{2(t^2+4u)}{h(h+2)(h+4)}.
$$

For a second row take $v'=-v/h+\sqrt{1-h^{-2}}\,w$, with $w$ uniform in the orthogonal complement. Applying the same second and fourth moments there, and writing $p=h^{-2}$, gives

$$
\mathbb E[a^2(v'^T A v')^2]
=p^2F+\frac{p(1-p)(4G-6F)}{h-1}
+\frac{(1-p)^2(2tU-4G+3F)}{(h-1)(h+1)}.
$$

Call the right side $H$. Expanding the variance of the sum yields $h^4[F+hH-mU^2]/m$, which simplifies to the expression above. This conditional calculation assumes fixed groups and a fixed transformation. Searching the same data for groups does not preserve that sampling law.

</details>

Let $z_i=\log(Z_i/\bar Z_i)$ and approximate the log variance by $v_i=\mathrm{Var}(Z_i)/\bar Z_i^2$. Neighboring populations at different scales also broaden radii. Denote each whitened residual sum by $b_i$ and set $a_i=(b_i+\sum_j b_j/N)/n_i$. If every radius vanishes, take equal scales. For the stationary two-step walk $P_Q^2=(D^{-1}Q)^2$ define

$$
L_{ij}=\frac{(a_i-a_j)^2}{a_i a_j},\quad
s_i=\log\left[1+\sum_j(P_Q^2)_{ij} L_{ij}\{1-(1+L_{ij}/4)^{-\nu}\}\right].
$$

By reversibility a two-step pair has the law of independent destinations from a common middle vertex at stationarity. The squared affinity between two Gaussian scale assignments in opposite orders is $(4a_i a_j/(a_i+a_j)^2)^\nu$. The term in braces is its complement. We use the corresponding fraction of the relative scale difference as the explained contribution. This subtraction models the scale field; it is not an exact decomposition of the fourth moment.

Estimate the common nonnegative excess as $e=\max(0,\sum_i\pi_i(z_i-s_i))$ with standard error $\sigma=(\sum_i\pi_i^2v_i)^{1/2}$. This approximation omits dependencies introduced by choosing the partition. Give zero and a positive exponential effect equal prior odds. The rate $a_0=1+d/2$ is the shape of a length-biased Gaussian squared radius in units of twice its variance per coordinate. This sets the dimensionless prior scale; it is a modeling convention. Integrating a normal observation likelihood against that exponential gives

$$
z=e/\sigma-a_0\sigma,\qquad
H=a_0\sigma\sqrt{2\pi}\,e^{z^2/2}\Phi(z).
$$

Multiply $e$ by the posterior support $H/(1+H)$, not by a significance indicator. Take the unshrunk value in the zero-error limit. With the resulting $\hat e$, set $q=a_0(\exp(\hat e)-1)$ and $\theta=q/(1+q)$, a fraction of radial variation. The positive-part estimate is a constraint on the common excess, not a rejection of any rows.

### How much information survives one step?

Put $P=D^{-1/2}QD^{-1/2}-\sqrt\pi\sqrt\pi^T$, subtracting the stationary mode. The fraction of a centered block indicator's squared norm retained after one step is $R_i=(P^2)_{ii}/(1-\pi_i)$. This follows by normalizing that indicator, multiplying by the symmetric walk and taking its squared norm. Mathematically $0\le R_i\le1$; use $\epsilon$ for a retention below numerical resolution. In v0.9.0, a coarse modularity quotient $Q_{\mathrm{mod}}$ and its combinatorial quotient Laplacian pseudoinverse $L_W^+$ supply continuous pair-locality weights $h_u = 1/(1 + \eta(u, m_{AB}))$ applied to pure reliability $w_i = \exp(-z_i)$ and fine-scale ($Q_0$) volume-weighted radial excess (see *Additions in v0.9.0* below); for a uniform single-module baseline this reduces to

$$
V=\frac{\nu}{2}\sum_i\pi_i\log\left[1+\theta(1-R_i)/R_i\right],\qquad
G=\sum_{ij} w_i P_{ij}^2 w_j,\qquad U=(\exp V-1)\exp(-G).
$$

A variance ratio multiplies volume by its $\nu/2$ power. The ratio here charges only the unresolved part of the lost contrast. With $w=1$, $G$ is the chi-square divergence of the joint walk endpoints from independent draws. The model interprets the weighted version as the mean number of informative contrasts in a Poisson approximation. Its zero-count probability discounts only the **extra** volume. The resulting $U$ is zero in the absence of excess scatter. No simulation enters the fit.

### A displacement cannot predict itself

For a pair of blocks with counts $a,b$ (not their graph volumes), define

$$
m=\frac{ab}{a+b},\qquad \Delta=\mu_A-\mu_B,\qquad y=\sqrt m\,\Delta .
$$

Let $c$ have entries $\sqrt{mn_i}/a$ on the original proposals now in $A$, $-\sqrt{mn_i}/b$ in $B$ and zero elsewhere. Then $\Vert c\Vert =1$, $c$ is orthogonal to the weighted intercept, and $Y^Tc=y$. Remove this direction before estimating the variation that can explain its displacement. With

$$
W=S_A+S_B+2s_0 I/d,\quad
v=\frac{\mathrm{tr}W}{(a+b)r},\quad
\alpha=\frac{(\mathrm{tr}W)^2}{d\mathrm{tr}(W^2)},
$$

set

$$
C=(1-\alpha)Y^T(I-cc^T)Y/(K-1),\qquad
L=(vI+C)^{-1},\qquad A=vL.
$$

The fraction of squared scatter along the identity matrix is exactly $\alpha$. We allow only the remaining fraction to be explained by the motion of other centers. In particular, if there is one center contrast, $C=0$ regardless of separation. This is an algebraic projection, **not** a claim that observations are held out of training.

<details>
<summary>Why the implementation needs just one small singular decomposition</summary>

Reflect the weighted intercept onto the first row and omit it. Compute the thin singular decomposition of $Y/\sqrt{K-1}$ on the remaining rows. Denote the left and right vectors by $U,V$ and the squared singular values by $p_j$. Let $b=U^Tc$, $k_j=v/(v+(1-\alpha)p_j)$ and $l_j=1-k_j$. The inverse of the downdated matrix follows from the rank-one inverse formula. In the span of $V$,

$$
D_{\ast} = \Vert (I-UU^T)c\Vert^2+\sum_j b_j^2 k_j,
\quad t_j=b_j\sqrt{k_j l_j/D_{\ast}},\qquad
V^T A V=\mathrm{diag}(k)+tt^T.
$$

$A$ is the identity on the remaining directions. The positive expansion for $D_{\ast}=1-\sum_j b_j^2l_j$ avoids a near cancellation. The orthogonal remainder is exactly zero when the full contrast space is spanned. Also

$$
y^TLy=\frac{K-1}{D_{\ast}}\sum_j\frac{b_j^2p_j}{v+(1-\alpha)p_j}.
$$

These identities give the traces, score and covariance memory without inverting a new full covariance for each pair.

</details>

Under an isotropic displacement with covariance $vI$, $\mathbb E[y^TLy]=\mathrm{tr}A$. Let $\mathrm{lack}=\max(0, 1 - (\hat\Delta^T(S_A+S_B)\hat\Delta + 2s_0/d)/((a+b)v))$ be the directional variance deficit along the unit chord $\hat\Delta$. In the Gaussian model with covariance $vI+C$, the information for a fractional change in $v$ is $I_v=\mathrm{tr}(A^2)/2$. Use the nonnegative excess $x=\max(0,(y^TLy - (a+b)\,\mathrm{lack})/\mathrm{tr}A-1)$. Compare one variance contrast of size $1+x$ with $a+b$ residual units at scale one. A common fit uses $1+x/(a+b+1)$; separate scales use one and $1+x$. The difference in the profiled Gaussian log likelihoods, weighted by the spherical share, is

$$
E=\alpha I_v\left[(a+b+1)\log\left(1+\frac{x}{a+b+1}\right)-\log(1+x)\right].
$$

The degrees of freedom here are an information approximation. To distinguish a particular assignment with those counts, subtract $H=\log\binom{a+b}{a}$, the code length under a uniform assignment. We use this penalty even though the search visits a smaller, dependent set of assignments.

### How much of a scale change is visible?

Form a centered field $f_i=\sqrt{n_i}(\log u_i-\overline{\log u})$, where $u_i=(\mathrm{tr} S_i+s_0)/n_i$ and the average uses counts. A single Gaussian outer product has expected squared Frobenius error $(\mathrm{tr}S)^2+\mathrm{tr}(S^2)$ relative to the true covariance; dividing by $\mathrm{tr}(S^2)$ gives $1+r$. In v0.14.0 the missing fraction omits the earlier $2(K-2)/r$ term and visible-fraction factor $[(\mathrm{tr}A)^2+\mathrm{tr}(A^2)]/[d(d+1)]$, and displacement evidence divides by contrast mass $m$ alone (omitting the earlier $1+U_{\ast}$ factor):

$$
m_0=1-\frac{(c^Tf)^2}{\Vert f\Vert^2+1+r},\qquad
U_{\ast}=m_0 U,\qquad \xi=\frac{\log(1+\exp(E-H))}{m}.
$$

The logarithm adds the unit reference to the alternative before taking the log. The division by $m$ is per unit of contrast mass. Both forces vary continuously with the profile evidence for a fixed candidate pair.

### Comparing scales when one block has few observations

Let $u_A=(\mathrm{tr}S_A+s_0)/a$ and similarly $u_B$. One prior residual restores the degree of freedom spent estimating each mean. For spherical Gaussians of effective rank $r$ and variances $u,v$, the negative log affinity at equal means is $(r/2)\log\cosh(\tfrac12\log(u/v))$. Estimate a **single** scale cost, allowing uncertainty in both measured scales:

$$
D_s=\frac r2\min_{u,v>0}\left[\log\cosh\left(\frac12\log\frac uv\right)
+a\,g(u_A/u)+b\,g(u_B/v)\right],\qquad g(t)=t-1-\log t.
$$

The last terms are likelihood losses for Gaussian residuals. In log scales this objective is strictly convex. Put $z=(u-v)/(u+v)$. The two derivatives at the minimum require $u_A/u=1+z/(2a)$ and $u_B/v=1-z/(2b)$. Define $p=u_A/[2b(u_A+u_B)]$, $q=u_B/[2a(u_A+u_B)]$ and $s=(u_A-u_B)/(u_A+u_B)$. Substitution gives $(p-q)z^2-(1+p+q)z+s=0$. Its admissible root is

$$
z=\frac{2s}{1+p+q+\sqrt{(1+p+q)^2-4(p-q)s}}.
$$

This also works when $p=q$. Equal scales cost zero. Repeating both samples makes the estimate approach the known-scale affinity. No count determines when to switch formulas.

### Continuous motion and the final profile

The part of a displacement predicted by other directions has operator $H=I-A$. Evaluate the energy-memory persistence using the current merged pair's own normalized scatter $S_{\mathrm{pair}}=W/\mathrm{tr}W$ and participation rank $r_{\mathrm{pair}}=(\mathrm{tr}W)^2/\mathrm{tr}(W^2)$ (rather than the stale pre-merge initial proposal scatter). For two standard normal vectors with cross-covariance $H$, the covariance of their quadratic energies with shapes $S_{\mathrm{pair}},T$ is $2\mathrm{tr}(S_{\mathrm{pair}}HTH)$. Each energy for a rotation of $S_{\mathrm{pair}}$ has variance $2/r_{\mathrm{pair}}$. Uniformly rotating the second shape gives mean $I/d$. This supplies an orientation-free reference for how long the local direction stays informative.

Let $h$ be an isotropic Gaussian perturbation with per-coordinate variance $s_0/[r\mathrm{tr}(A^2)]$, so $\mathbb E\Vert Ah\Vert^2=s_0/r$. The linear score $h^TLy$ has variance $\phi=s_0\Vert Ly\Vert^2/[r\mathrm{tr}(A^2)]$. Its characteristic function gives $\exp(-\phi/2)$ for a crossing. A return has two crossings. Projecting energy memory onto a scalar first-order Markov process, v0.14.0 uses $L(S_{\mathrm{pair}})$ directly without dividing by the orientation-free reference $L(I/d)$:

$$
\rho(S_{\mathrm{pair}})=e^{-\phi}\frac{\mathrm{tr}(S_{\mathrm{pair}}HS_{\mathrm{pair}}H)}{\mathrm{tr}(S_{\mathrm{pair}}^2)},\qquad
F=L(S_{\mathrm{pair}})=\frac{1+\rho(S_{\mathrm{pair}})}{1-\rho(S_{\mathrm{pair}})}.
$$

The middle expression sums the two-sided geometric autocorrelation. This is a model for persistence, not an assertion that the full graph has only one decay time. Near unit memory, the implementation computes the lost fraction with complementary traces and nonnegative residuals.

There are two possible origins of a displacement under a common population. Their relative affinities use the **same** $D_s$ and $\xi$.

* **Measured centers.** Write $u=u_A+u_B$, $t=(\Vert \mu_A\Vert^2+\Vert \mu_B\Vert^2)/u$ and $I_t=(r/2)[t/(1+t)]^2$. For unrelated Gaussian centers with difference covariance $tu\mathrm{diag}(\lambda)$, integrating their squared location affinity gives $\prod_j(1+r t\lambda_j)^{-1/2}$. Divide by its square root. Weight by the fraction $I_t/(1+I_t)$ of information relative to one prior unit:

$$
B_1=\frac{I_t}{1+I_t}\prod_j (1+r t\lambda_j)^{1/4}
\exp\left(-\frac{r\Vert \Delta\Vert^2}{4u}-D_s-\xi\right).
$$

* **Motion along a continuous surface.** Here the displacement along the surface need not be small. Write $e_R=CR-1$ for the excess resistance from the **cut conductance** $C$ above. Only $1/(1+e_R)$ of the energy is aligned with the imposed step. Give an unresolved scale neutral affinity with odds $m_0e_R$ and the measured scale affinity $\exp(-D_s)$ otherwise. Averaging survival at the aligned rate over unit exponential time gives

$$
B_2= F\,\frac{m_0 e_R+\exp(-D_s)}{1+m_0 e_R}
\frac{1}{1+\xi/(1+e_R)}.
$$

Maximizing the linear combination $p B_1+(1-p)B_2$ over $0\le p\le1$ gives a single profile, evaluated for **every** contact:

$$
B=U_{\ast}+\max(B_1,B_2).
$$

This is a composite affinity, not a posterior probability. The additive excess, the information weights, the prior units, the exponential time and the choice to maximize rather than average are model assumptions. Both profiles are computed before the one merge decision; neither supplies a second pass over rejected boundaries.

## Hierarchy and prediction

[The estimator](src/fissure/_core.py) orders the fitted leaves lexicographically by their count-weighted site centers. It then combines the pair with the largest $W(A,B)/\sqrt{V_A V_B}$ and updates the contacts and volumes. Once no contacts remain, order disconnected components by the increase in within-group scatter, $ab\Vert \mu_A-\mu_B\Vert^2/(a+b)$. The nearest-neighbor chain implements weighted Ward linkage. The four linkage columns are the two child IDs, **merge order** and number of leaves in the union, not observation count. There is no distance scale or significance attached to the heights.

For $1\le k\le K_{\rm fit}$, `cut(k)` applies the first $\max(0,K_{\rm fit}-k)$ joins of `linkage_`, which keeps shape $(K_{\rm fit}-1)\times 4$ indexing the fitted leaves. When coarsening merged $M_{\rm cand}>K_{\rm fit}$ candidate proposals, those $M_{\rm cand}-K_{\rm fit}$ merges form a binary forest rooted at the $K_{\rm fit}$ fitted groups. After coarsening finishes, the $M_{\rm cand}$ candidate leaves are ordered lexicographically by their count-weighted site centers, and the sub-canonical forest is unwound from its roots with a min-heap over currently exposed merged nodes keyed by their merge log-margin $\log(3JRP^2B)-\log M\ge 0$ (zero on exact equality), breaking ties by the canonical smallest-leaf IDs of the two children. Reversing that unwind sequence produces a child-before-parent join table of shape $(M_{\rm cand}-K_{\rm fit})\times 2$. For $K_{\rm fit}<k\le M_{\rm cand}$, `cut(k)` applies the first $M_{\rm cand}-k$ joins of that table, so every cut is a strict nested refinement of `cut(k-1)` and of `labels_`. Requests above $M_{\rm cand}$ clamp at $M_{\rm cand}$ (`stats_['n_candidates']`). The cut and prediction never affect the training labels or the fitted merge decisions. The legacy statistic `n_certified_splits` counts the fitted leaves minus one; it does not count hypothesis tests. `n_merges_tested` counts actual evaluations on the forest, including comparisons that did not merge.

For prediction, use the reference coordinates and the same neighbor count, but a new interpolation rule. The stored shell energy $s_i$ is the median squared-distance excess without the graph's global limit. The floor $\epsilon(\rho_i^2+\epsilon)$ in the normalized coordinates gives a representable scale at ties. For query $q$ let $d_i$ be the distance to neighbor $i$, $\rho_q$ the minimum, and $s_q$ its corresponding shell energy. The unnormalized vote is

$$
c_i\left(\frac{\rho_q}{d_i}\right)^2
\exp\left[-\frac12\left(\frac{d_i^2-\rho_q^2}{s_q}+\frac{(d_i^2-\rho_i^2)_+}{s_i}\right)\right].
$$

At zero distance the ratio is one on exact matches and zero elsewhere. Sum by fitted label and normalize. The novelty score is $\sqrt{\sum_i d_i^2/\sum_i(\rho_i^2+s_i)}$. With just one reference point the vote is one and novelty is its normalized distance. A confidence is the maximum leaf vote, not a calibrated probability. For $k\le K_{\rm fit}$, `predict(..., n_clusters=k)` maps the winning leaf through the same linkage as `cut(k)`; it does not maximize a second time over summed coarse votes. For $k>K_{\rm fit}$ when sub-canonical merges were recorded, `predict(..., n_clusters=k)` maps the stored site-level candidate labels through the same fine cut as `cut(k)` and sums the same normalized neighbor weights over those $\min(k,M_{\rm cand})$ groups (reporting the winning group and its summed vote as confidence); older saved references without the sub-canonical tree clamp at $K_{\rm fit}$. A training row need not be its own nearest site after compression.

[The AnnData interface](src/fissure/tl.py) saves the fitted reference itself. A reader for older files reconstructs the previous ordering when the coordinates were not stored. That compatibility reader has no role in a new fit.

## Cost and numerical scope

* All fitting rows are used. Large inputs are read in tiles, with a packed sort key and then an integer order, an owner index and a label per observation (plus one compact `uint8`/`uint16` candidate label per observation when $M_{\rm cand}>K_{\rm fit}$, and the bounded site-level candidate labels and $(M_{\rm cand}-K_{\rm fit})\times 2$ join table when saving to AnnData). A dense floating-point input still costs $ND$ numbers. Sparse input uses CSR and densifies working tiles; conversion can also allocate memory. Streaming here means bounded work tables and repeated access to the input, not one pass over a non-seekable file.
* With $n$ sites the full neighbor search costs $O(n^2D)$. Above capacity, assigning $U$ distinct points to sites costs up to $O(UnD)$. Shared destinations take $O(nk^2)$ time and the graph takes $O(nk)$ space. An interval or line can have much wider neighborhoods than a high-dimensional cloud.
* For tall matrices, QR takes order $ND^2$ work in the usual regime where a tile has at least $D$ rows. Factoring the stacked triangular factor at each tile adds $O(D^3)$ per tile. For a short, wide matrix a rectangular SVD costs $O(N^2 D)$. Effective-rank reduction of wide inputs does not make a dense, very wide expression matrix inexpensive. For low-rank blocks ($r < d$), the model stores thin centered $r \times d$ factors rather than dense $d \times d$ matrices, bounding total scatter memory across the partition tree by $2Nd$ float64 entries (switching to dense $d \times d$ only once $r \ge d$).
* Spectral sweeps, coordinate moves and linear solves are data dependent. In particular, nearly degenerate modes may be slow; failure to converge is not a reason to report a different partition. Each successful contraction removes a block. Each connected pair solve uses sparse matrix products and a segment tree for contour areas. For $k_c$ disconnected components, Ward's final ordering can take $O(k_c^2D)$ time, with linear extra storage in $k_c$ apart from the component coordinates.
* Changing a row's position in the input does not change the intended measure. Translating the whole input and multiplying by a common positive scale cancel in the normalization. Multiplying the entire contact measure by a constant multiplies $M$ and $P$ by that constant and divides $R$ by it. Neither statement implies invariance to rescaling individual features. Lexicographic ties, finite precision and projected site selection can matter, including under rotations. Exact agreement on a set of devices or row permutations is an empirical result on that set.

The implementation uses finite tiling budgets for rows (32 MiB), tall QR (2 MiB) and accelerator scores (128 MiB). It chooses independent CPU tasks and tile widths for locality. A prefetch of about $p\sqrt p$ neighbors is an allocation estimate: if the fitted width is larger the search is repeated. No such tiling parameter selects or suppresses a population. In contrast, **the packed capacity can change a partition**, as can the empirical bandwidth, search objective, quadrature rule and profile assumptions. They are part of the method. Zero tuning knobs does not mean a unique estimator follows from first principles.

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


## v0.8.0 Extensions (Zero New Constants)

1. **Exact disconnected-component Markov direct sum (`_core.py`, `tl.py`):** When the reversible contact graph $W$ has $n_{\mathrm{cc}} > 1$ connected components, each component is an independent Markov chain with zero transition rate to all others and is fitted on its own empirical support (`quadrature`, `graph`, `propose`, `coarsen`). Canonical component leaves, `linkage_`, fine-cut merges, and Shepard online transfer compose canonically (`ARI = 1.000000` context invariance across disconnected stacks; byte-identical on all $n_{\mathrm{cc}} = 1$ datasets).
2. **Exact DC Schur-complement parallel bypass (`_stats.py:_dc_bypass`):** Evaluating the induced two-block resistance on $A \cup B$ deletes parallel paths through other blocks $C$ in the same connected component. Eliminating $C$ from the quotient Laplacian $L_Q$ yields the exact infinite-time effective conductance $C_{\mathrm{DC}}(i, j) = Q_{ij} + Q_{i,C} L_{CC}^{-1} Q_{C,j}$ and dimensionless amplification $\kappa = C_{\mathrm{DC}}(i, j) / Q_{ij} \ge 1$, entering the merge criterion as $3 J R P^2 B \kappa \ge M$ with `_eval_overlap` evaluated directly at $\kappa r$ (a single continuous zero-constant extension, with exact Rayleigh upper-bound skipping $\kappa \le \kappa_{\max}$).
3. **Finite-sample Wishart effective-rank contraction (`_stats.py:_background`):** For an $m_i$-row centered block ($h_i = m_i - 1$ degrees of freedom) in $d$ dimensions, finite-sample Wishart scatter satisfies $\mathbb{E}[\mathrm{tr}(T_i^2)] \sim 1/d + 1/h_i$, yielding leading-order effective-rank contraction $h_i / (h_i + d)$ applied to the radial excess prior rate $a_0 = 1 + \frac{d}{2}\sum_i s_i \frac{h_i}{h_i + d}$ and per-block scale-volume dimension $\nu_i = \nu \frac{h_i}{h_i + d}$ ($\to \nu$ when $m_i \gg d$).
4. **Empty `(N, 0)` latent handling & integer-checked AnnData depth diagnostics (`_core.py`, `tl.py`):** Zero-column `(N, 0)` latents emit a `UserWarning` and return a valid single-cluster `K = 1` model; `fissure.tl.fissure()` reports continuous per-split Spearman depth correlations in `adata.uns[key_added]["depth_association"]` strictly from verified integer count matrices or explicit library-size columns (`UserWarning` + `source="none"` when `layers['counts']` holds non-integer floats, `source="none"` quietly on plain float `raw.X`/`adata.X`, and `source="backed_skipped"` on backed HDF5/Zarr datasets; zero clustering veto).


## Additions in v0.9.0

1. **Unbiased Voronoi spread above 65,536 observations (`_support.py`, `_knn.py`, `_scope.py`):** When empirical quadrature compresses $N > 65{,}536$ observations into weighted Voronoi centroids $\mu_i$, centroid averaging removes within-cell variance $v_i = \frac{1}{m_i}\sum_{x\in S_i}\|x - \mu_i\|^2$ and biases squared centroid distances downward by $-(v_i + v_j)$. Exact Chan–Welford tracking records $v_i$ (`None` when $N \le 65{,}536$, so smaller inputs are byte-identical) and evaluates exact unbiased expected pairwise squared distance $\mathbb{E}[\|X - Y\|^2] = \|\mu_i - \mu_j\|^2 + v_i + v_j$ during k-NN ranking and pilot scaling (without modifying site jump lengths in `_jumps`, and keeping frozen prediction radii in `_scope.contacts` on exact raw Euclidean site distances to match query distances in `_vote`).
2. **Tarjan 2-vertex-connected pilot scope and permutation-equivariant spectral refinement (`_scope.py`, `_graph.py`, `_propose.py`):** The mutual pilot contact graph is partitioned into maximal 2-vertex-connected blocks via Tarjan's algorithm to scope local neighborhood widths and modularity initialization without deleting any contact edge. Spectral bisection starts from the measured 2-step return probability (returning no split when constant), preserving row-permutation invariance on symmetric cycles.
3. **Proposal-invariant local background with fine-scale radial excess (`_stats.py`):** A coarse modularity quotient $Q_{\mathrm{mod}}$ and the exact Moore–Penrose pseudoinverse $L_W^+$ of its combinatorial quotient Laplacian define the dimensionless relaxation steps per observation $\eta(u, m_{AB}) = M_{u, m_{AB}} R_W(u, m_{AB}) / (n_u + n_{m_{AB}})$ and locality weights $h_u = 1 / (1 + \eta(u, m_{AB}))$. Each candidate pair $(A, B)$ evaluates its shift-invariant local origin $\mu_0$, intensive local witness count $G_{\mathrm{loc}} = h^T M_{\mathrm{wit}} h$ (with pure reliability $w_i = \exp(-z_i)$), and volume-weighted fine-scale ($Q_0$) radial excess strictly locally.
4. **Signed directional scale-gradient discount (`_stats.py`, superseded in v0.10.0 by `_adjusted_scale_distance`):** Along the pair displacement $\Delta = \mu_A - \mu_B$, the third-moment directional variance gradient predicts the signed log-spread gap $d_{\mathrm{geo}} = \mathrm{sign}(z^T \Delta)\sqrt{G}\,\|\Delta\|^2 / \sqrt{\Delta^T K \Delta}$ expected from a smooth scale/depth gradient alone. The signed explained fraction $f = \mathrm{clip}(d_{\mathrm{geo}} / \log(v_A / v_B), 0, 1)$ discounts the scale-mismatch shape penalty smoothly via $\text{shape} \leftarrow \text{shape} / (1 + \tfrac{1}{2}\,\text{rank}\,G\,f)$ (zero discount whenever the gradient contradicts the observed spread gap).
5. **Two-state Markov persistence conditioning (`_stats.py:_merge_base`, `_eval_overlap`):** Let $\lambda_{\mathrm{persist}} = 1 - W_{\mathrm{ind}}(A, B) / m_{AB} = r_A + r_B - 1$ be the 1-step persistence eigenvalue of the induced 2-state chain on $(A, B)$. Conditioning chart resistance odds on persistence, $\text{odds} = (\text{residual} / \lambda_{\mathrm{persist}})\,\text{missing}$ for $\lambda_{\mathrm{persist}} > 0$ (and chart $= 0$ when $\lambda_{\mathrm{persist}} \le 0$ or `odds` is non-finite), leaves genuine clusters ($\lambda_{\mathrm{persist}} \to 1$) unchanged while preventing pure anti-communities ($w_{\mathrm{cross}} \to 1, \lambda_{\mathrm{persist}} \le 0$) from vetoing positive diffusion merges.
6. **Deterministic parallel multi-component execution (`_core.py`):** Disconnected components run concurrently via a CUDA-free POSIX fork helper over 64-byte-aligned shared memory (skipping when `sys.frozen` is set, enforcing a 15 s handshake timeout with clean serial fallback on boot/platform failure, and guaranteeing zero `/dev/shm` leaks on interrupts), remaining 100% byte-identical to serial execution in all fitted outputs (component sub-models run inside the CPU worker pool record `device='cpu'`).

## Additions in v0.10.0

1. **Zero-KDE inverse 1D Fisher scale-gradient residualization (`_stats.py:_block_scale_ridge`, `_chord_overlap`, `_adjusted_scale_distance`):** Replaces the count-weighted pooled radial-gradient estimator with scale-standardized per-block ridge predictors $(G_b, \hat{d}_b)$ computed in each endpoint's own variance units $\sqrt{v_b}$, weighted by the squared inverse 1D Fisher F-ratio along $\Delta = \mu_A - \mu_B$, $\mathrm{inv\_f} = \min(1, (p_A \sigma_{A,u}^2 + p_B \sigma_{B,u}^2)/(p_A p_B \|\Delta\|^2)) \in [0, 1]$ from existing block second moments. With signed linear explained fraction $f_b = \mathrm{clip}(\hat{d}_b / \log(v_A / v_B), 0, 1)$ (zero on contradicting sign) and conjugate weights $s_b = \tfrac{1}{2}\,\mathrm{rank}\,\mathrm{inv\_f}^2\,G_b\,f_b$, the adjusted scale distance evaluates $\min(S_0, S(v_A e^{-\theta/2}, v_B e^{+\theta/2})) / (1 + s_A + s_B)$ where $\theta = \mathrm{clip}((s_A \hat{d}_A + s_B \hat{d}_B)/(1 + s_A + s_B), 0, \log(v_A/v_B))$.
2. **Fused single-GEMM dual-metric k-NN above 65,536 observations (`_knn.py:compute_knn_dual`, `_scope.py:contacts`):** Computes the raw pairwise squared-distance tile once per block on both CUDA and CPU, extracting exact raw Euclidean prediction radii and spread-corrected ($\|\mu_i - \mu_j\|^2 + v_i + v_j$) graph neighbors from the same tile with zero second GEMM, paired with FLOP-scaled zero-copy `_ordered` ranking (byte-identical outputs to separate passes).
3. **Exact positive incident sums and refit hygiene (`_stats.py:coarsen`, `_core.py`):** Recomputes surviving external edge totals in `coarsen()` as exact positive sums over surviving neighbors rather than repeated subtractions (eliminating $-10^{-14}$ floating-point cancellation drift) and resets all fitted attributes cleanly when refitting an estimator on zero-feature `(N, 0)` inputs.

## Additions in v0.11.0

1. **Elapsed-time weighted-median diffusion clock (`_graph.py:_jumps`):** Replaces the arithmetic-mean global jump-kurtosis clock $\sum_i e_i r_i / \sum_i e_i$ with the exact tie-invariant $e_i$-weighted median of per-site length-biased jump duration $r_i = \mathbb{E}[d^4 \mid i] / \mathbb{E}[d^2 \mid i]^2 \ge 1$ under the identical physical measure $e_i = \sum_j w_{ij} d_{ij}^2$. A sparse $1\%$ radial starburst tip cannot inflate the global merge clock, restoring biological lobe separation on starburst embeddings while preserving exact shift, rotation, scale, and permutation invariance.
2. **1D Gaussian-split excess overlap (`_stats.py:_chord_overlap`, `_adjusted_scale_distance`):** Replaces the heuristic squared inverse Fisher ratio $\mathrm{inv\_f}^2$ with $\exp(-2 \max(0, F_{1\mathrm{D}} - F_0))$, where $F_0 = 2 / (\pi - 2)$ is the exact ANOVA F-ratio of a median-cut standard Gaussian and $c_m = \tfrac{1}{2}\,\mathrm{rank}\,\mathrm{overlap}$ (both the $\tfrac{1}{2}$ factor and the decay rate $2$ remain tracked as sensitive constants on depth ramps).
3. **Isotropic Wilkinson IEEE-754 tie-band resolution (`_knn.py:_resolve_tie_rows`, `_sort_tol_runs`, `_scope.py:contacts`):** Applies the existing direct-difference Wilkinson rounding bound $\mathrm{tol}_i = (d + 4)\,\varepsilon\,(2\sqrt{d_k}(2\|x_i\| + \sqrt{d_k}) + d_k)$ across boundary and internal neighbor shells in `contacts()` (`isotropic_ties=True`), breaking numerically indistinguishable ties symmetrically via a SplitMix64 unordered-pair hash over canonically ordered sites (executed via thread-safe `nogil` chunks in `ThreadPoolExecutor`). Eliminates $\pm 1$-ULP IEEE-754 mantissa rounding walls on discrete lattices while remaining $100\%$ bit-identical on continuous inputs and invariant to row order and shifts (on tied discrete lattices, both column permutations and the fixed SplitMix64 hash constant can affect tie-breaking order, whereas continuous inputs never invoke the tie step and have zero sensitivity to either).
4. **Exact $O(N D)$ thin-factor scatter engine (`_stats.py:_Moments`, `_sum_scatter`, `_whitened_concentration`):** Eliminates all three $O(k_0 D^2)$ dense scatter allocations by storing thin centered $r \times D$ factors $Z$ ($S = Z^\top Z$) whenever $r < D$ (bounding total scatter memory across any partition tree by $2 N D \cdot 8$ bytes) and computing exact quadratic forms, matrix-vector products, orthogonal innovations, and spectral Gram traces $\mathrm{tr}((R^\top R)^p) = \mathrm{tr}((R R^\top)^p)$ without materializing $(D, D)$ matrices.

## Additions in v0.12.0

1. **Symmetric Khintchine-Gabriel + 2-step return witness penalty (`_stats.py`):** Retains the $`d`$-dimensional radial-noise term `infl`, the local witness penalty $`-\max(0, g_{\mathrm{loc}})`$, and the 1D Gaussian-split scale-gradient discount, while subtracting $`\max(0, g_{\mathrm{gab}})`$ with $`g_{\mathrm{gab}} = \log\text{-odds}(\mathrm{ret}_f) + \log\text{-odds}(\mathrm{bey}_f)`$. On the coarse modularity blocks $`m \in \{1,\dots,k_m\}`$ with volume-weighted global coarse mean $`\bar{\mu}`$, offsets $`\Delta_m = \mu_m - \bar{\mu}`$, and local weights $`p_{\mathrm{loc}}`$, let $`b_m = (P_{\mathrm{mod}}^2 \Delta)_m`$ be the two-step returned centroid offset from $`\bar{\mu}`$; then $`\mathrm{ret}_f = (p_{\mathrm{loc}}^\top \langle b, \Delta \rangle) / (p_{\mathrm{loc}}^\top \|\Delta\|^2)`$ is the locally weighted two-step return fraction. For each pair of coarse blocks $`(u, v)`$ with squared gap $`g_{uv} = \|\mu_u - \mu_v\|^2 > 0`$, directional standard deviation $`w_{uv} = \sqrt{(\max(0, \Delta_{uv}^\top S_u \Delta_{uv} / g_{uv}) + r^2 / d) / n_u}`$ (computed via thin factors in $`O(N d)`$), and Gabriel-graph neighbour filter keeping only pairs with no third block $`w`$ satisfying $`g_{uw} + g_{wv} < (1 - \sqrt{\varepsilon}) g_{uv}`$, the Khintchine unimodal excess is $`\mathrm{beyond}_{uv} = \max(0, 1 - 3(w_{uv} + w_{vu})^2 / g_{uv})`$ (cutting a unimodal law at its mode separates half-means by at most $`\sqrt{3}(s_a + s_b)`$), and $`\mathrm{bey}_f = \sum_{u,v} e_{uv}\,\mathrm{beyond}_{uv} / \sum_{u,v} e_{uv}`$ with $`e_{uv} = p_{\mathrm{loc},u} p_{\mathrm{loc},v} g_{uv}`$ over surviving Gabriel pairs. Rescues small-$`N`$ structure ($`N = 150\text{--}1{,}200`$) and $`0.2\%`$ rare pockets; stays zero on homogeneous clouds and depth nulls while remaining smooth and bounded on curved sheets, lines, and rings.
2. **Zero-hash comonotone tie-shell operator (`_knn.py:tie_shells`, `_scope.py:resolution_shell`, `_graph.py:_shared_shell_union`):** Replaces the SplitMix64 tie hash completely (deleting all hash constants) with exact comonotone tie-shell coupling over Wilkinson-indistinguishable boundary shells:
   $$W_{ij} = p_{ij} K_{ij} + p_{ji} K_{ji} + \min(p_{ij}, p_{ji})\max(D_{ij}, D_{ji}) + (p_{ij} - p_{ji})_+ D_{ij} + (p_{ji} - p_{ij})_+ D_{ji}.$$
   Restores strict zero-RNG/zero-hash determinism ($0\%$ seed sensitivity on tied panels), restores $0/72$ single-category one-hot nulls, achieves $96/96$ column-permutation $K$ invariance on tied mixtures, and reduces algebraically to exact `v0.11.0` on all continuous inputs.

### v0.14.0 unified merge law and exact solvers

Version 0.14.0 retires the empirical scale-discount rate $`2.0`$ from `_adjusted_scale_distance`, deletes the prior two-state persistence conditioning term, and keeps both localized per-module background origin and Haar-variance radial noise shrinkage. Five changes define the release:

1. **Exact unimodal bound (`_one_mode`) and spread distance (`_spread_distance`).** Along the unit chord between two candidate means, the best two-way cut separates the halves with variance at least $`r^2 / 3`$ on the lighter side (Khintchine's bound for unimodal densities) and $`r^2 \rho (1 + 3s)/(3(1+s)^3)`$ on the heavier side, where $`\rho \le 1`$ is the mass ratio and $`s = \sqrt{1 - \rho}`$. Any split attainable by a single unimodal density receives unit affinity (`1.0`); only excess separation beyond that bound charges the merge test, replacing the prior heuristic rate $`2.0`$.
2. **Directional variance-deficit (`lack`) and home-face diffusion bypass.** In the innovation energy, the directional variance-deficit term `lack = max(0, 1 - (along + iso)/(n v))` removes false energy along under-dispersed discrete directions, cutting sparse `k-of-n` false splits from 92/432 to 35/432. Exact block-vs-home diffusion interfaces (`layout.pairs` on each open connected home) recover finer real-atlas structure (`davie2018_drosophila_57k` +9.3 pp ARI, `Fashion-MNIST` +2.0 pp ARI, `packer2019` named-cell ARI 0.568 → 0.752), while localized background origin and Haar-variance noise shrinkage preserve `40/40` rare `20/10k` detection and `3/3` `duo_koh` bridges at `1.000`.
3. **Zero-magic-constant CG floor and rank-deficient eigensolver.** In the resistance solver (`csrc/pair.hpp`, `src/fissure/_stats.py`), the stopping level $`\varepsilon \max(\|r\|_2^2, \varepsilon (\|D^{-1/2} c\|_2^2 + \|D^{-1/2} b\|_2^2))`$ tracks the floating-point rounding floor of the right-hand difference, eliminating cancellation failures on touching single-site proposals at 100M rows. For wide rank-deficient matrices, `csrc/spectrum.hpp` uses blocked streaming QR with exact zero-column pruning and a scale-normalized implicit QL off-diagonal test $`|e_q| \le \varepsilon \max(\|T\|, |d_q| + |d_{q+1}|)`$ so singular repeated-row inputs converge without stalling.
4. **Simplified missing-information, displacement-evidence, and energy-memory terms.** Missing information uses $`m_0 = 1 - (c^T f)^2 / (\|f\|^2 + 1 + r)`$ (dropping $`2(K-2)/r`$ and the visible-fraction multiplier $`[(\mathrm{tr}A)^2+\mathrm{tr}(A^2)]/[d(d+1)]`$), displacement evidence uses $`\xi = \log(1 + \exp(E - H)) / m`$ (dropping the $`1 + U_{\ast}`$ denominator), and energy memory uses $`F = L(S_{\mathrm{pair}})`$ directly (dropping the $`L(I/d)`$ ratio).
5. **Dense-matrix formula verification.** `tests/test_contrast.py::test_v0140_contact_matches_explicit_dense_matrices` checks innovation, missing information, and memory directly against explicit dense matrix inverses (`< 1e-10` relative error).


### v0.15.0 strip-unit leaving, debiased longest-axis reach, and streaming GPU execution

Version 0.15.0 adds two zero-tuning geometric accounts to the merge test while keeping the v0.14.0 localized background (`_local_context`), Khintchine unimodal spread bound (`_one_mode`), and Stage-1 proposals unchanged:

1. **Strip-unit leaving account ($`\pi^2 / 3`$):** In a uniform strip cut in two, the walk remembers which half it is in for $`\ell^2 / 12`$ steps, whereas the slowest internal mode inside one half decays in $`(\ell / 2)^2 / \pi^2`$ steps — a dimensionless ratio of $`\pi^2 / 3 \approx 3.29`$. Because no block of a graph forgets an internal mode in less than one step, a pair whose next step leaves the smaller block at rate $`q_{\text{eff}} = q / (1 + r)`$ faster than $`3 / \pi^2`$ has log-odds $`\log(q_{\text{eff}} \, \pi^2 / 3) \ge 0`$ of belonging to one population. At a block's mouth in `shared()`, this leaving account combines with the diffusion/overlap account like conductors in parallel (`logaddexp`).
2. **Debiased unimodal longest-axis reach:** When diffusion, overlap, and leaving do not merge a pair, FISSURE evaluates the probability that the displacement axis aligns with a block's single longest axis (via Lanczos `fissure_longest`, taking off first-order Wishart sampling bias from both the typical random-direction scatter $`\|S\|_F^2 / \operatorname{tr} S`$ and the top eigenvalue), weighted by the Khintchine unimodal affinity `_one_mode` along that axis. A valley of the walk ($`b < 0`$) counts against this account, while the absence of a valley adds no spurious boost (`min(b, 0) + reach`).
3. **Bit-exact GPU diffusion, projection caching, and bounded-window streaming:** On CUDA devices, large arranged contact graphs diffuse directly on the GPU (`DeviceSystem`, gated to `contacts >= 262,144` so small and homogeneous inputs incur zero launch overhead), repeated line projections above $`2^{17}`$ rows stay GPU-resident (`Projection`), and read-only contiguous Linux `mmap` tables stream through bounded 256 MiB canonical page windows (`RowPages`) with immediate `MADV_DONTNEED` page retirement. All three optimizations are bit-exact to CPU and pure-Python fallback.

### Memory-mapped streaming and temporary storage (v0.15.0)

When fitting a read-only memory-mapped dense float32/float64 array on Linux, `RowStore` arranges rows into canonical page order inside an unlinked temporary file (roughly `1×` the table's byte size in `TMPDIR`, ~18.6 GiB for `100M × 50` float32) so streaming passes stay sequential and peak host RSS stays below half the table size (`8.58 GiB`). If temporary disk space is insufficient or unavailable, `Rows` closes the temporary file and falls back seamlessly to direct reads from the caller's mapping with bit-identical output (host RSS then rises above the table size, e.g. 4.51 GiB vs. 1.82 GiB on a 3.73 GiB 20M table).

### v0.16.0 symmetric two-sided strip-unit leaving and GPU-resident caching

Version 0.16.0 adds zero new constants and keeps the v0.15.0 localized background (`_local_context`), Khintchine unimodal spread bound (`_one_mode`), `closed()` mouth rule, and sub-epsilon graph hygiene intact, while introducing two improvements:

1. **Symmetric two-sided strip-unit leaving (`coarsen()` in `_native/_stats.py` and `_stats.py`):** Whenever no single spanning-forest pair merges directly, FISSURE inspects every forest endpoint $`i`$ whose total leaving share $`s_i = \sum_{j \ne i} L_{ij} / V_i`$ satisfies $`s_i \pi^2 / 3 \ge 1`$, evaluates its block-vs-rest resistance $`r_i`$ (`faces`), and scores $`m_i = \log(\frac{s_i}{1 + r_i} \cdot \frac{\pi^2}{3})`$. Before falling back to `shared()`, it merges the spanning-forest edge $`(i, j)`$ with the largest two-sided score $`\min(m_i, m_j) \ge 0`$ (breaking ties by forest order). Requiring both endpoints to exceed the uniform-strip leaving rate ensures that a small cluster or central hub never merges unilaterally into a closed neighbor (`0/144` hubs, `0/64` heavy-tailed mixtures, `0/288` random-center 20–60-group mixtures, `0/48` real-shaped mixtures, and all real atlases unchanged), while cutting false splits on independent categorical columns of equal weight `3.15×` (`41 → 13 / 144` published, `21 → 6 / 144` expanded, `36 → 3 / 108` fresh unseen) using only the existing v0.15.0 $`\pi^2 / 3`$ ratio. Its known geometric dual is a high-dimensional regular simplex of many equidistant groups of equal or near-equal size (20–40 groups at 5–7 SD in 40–80D: 70/432 worsen, mean ARI `0.7227 → 0.6839`, and 40 equal 80D groups at 6 SD can merge into one cluster).
2. **GPU-resident page caching & batched CUDA execution:** Keeps single-connected and medium-scale tables resident in GPU memory (`20.84 GiB` VRAM for `100M × 50` single-connected on an L4, running `2.29×` faster: `281.4 → 123.0 s` across 3 alternating runs at `3.50×` lower host RSS `24.98 → 7.15 GiB`), while grouped mapped tables cache up to half of free GPU memory in `CachedRanges` (~11 GiB on an L4, matching `11.34 GiB` measured) and spill overflow pages to a temporary file in `TMPDIR` (unlinked on exit, running `100M × 50` 40-class `2.07×` faster: `540.3 → 261.3 s`, ARI 1.000). Verified bit-identical across `CPU == CUDA`, native vs. Python fallback, and `1M–3M`-row in-core vs. original/sorted/shuffled mapped layouts.


---

## v0.17.0 Additions: Scale-Free Rare Proposal Refinement, Fixed-Pilot Woodbury Innovation, Hierarchical Coarsening, and Exit-Destination Odds

### 1. Scale-free neighbor-copy risk refinement (`csrc/sweep.hpp`, `csrc/propose.hpp`, `src/fissure/_propose.py`)

Starting from the connected modularity/information-gain pilot partition $z_{\mathrm{pilot}}$, each pilot block $P$ with $|P| \ge 4$ is refined by solving the smallest non-trivial eigenpair $(\lambda_0, v_0)$ of the degree-normalized Dirichlet operator

$$L_{\mathrm{copy}} = I - D^{-1/2} W_P D^{-1/2} + 2 r r^T, \qquad r_i = \sqrt{d_i / V_P},$$

whose smallest eigenvalue satisfies $\lambda_0 = 1 - \rho$, where $\rho$ is the continuous lag-1 autocorrelation of the mode $f = D^{-1/2} v_0$ on the full reversible walk restricted to $P$. For every prefix bipartition $(A, B)$ along $f$ with at least two sites on each side and volume shares $(p, q)$, the empirical lag-1 binary indicator correlation is

$$r_{\mathrm{emp}}(A, B) = q \frac{L_A}{V_A} + p \frac{L_B}{V_B} - \frac{W(A, B)}{V_P p q},$$

and the continuous bivariate Gaussian-copula benchmark correlation at threshold $z = \Phi^{-1}(p)$ is evaluated to machine precision ($< 10^{-14}$) via 12-point Gauss-Legendre quadrature of Plackett's identity:

$$r_{\mathrm{cop}}(p, \rho) = \frac{1}{2\pi p q} \int_0^{\rho} \frac{\exp(-z^2 / (1 + u))}{\sqrt{1 - u^2}} \, du.$$

A prefix split is accepted when $r_{\mathrm{emp}} > 1/2$ and $r_{\mathrm{emp}} > r_{\mathrm{cop}}(p, \rho)$, maximizing half the stationary squared-error risk gain $p q (r_{\mathrm{emp}} - r_{\mathrm{cop}})$. Because every accepted split places at least two sites on each side, recursion strictly shrinks every child component and terminates finitely with zero depth cap.

### 2. Decoupled fixed-pilot background via exact rank-2 Woodbury downdate

Refining candidate granularity must not perturb the nuisance covariance estimator built from the coarse pilot partition $z_{\mathrm{pilot}}$. Holding the pilot contrast basis $M_0 \in \mathbb{R}^{k_0 \times d}$ fixed, any fine unit contrast $f$ projects out of $M_0$ via the rank-1 update $M_{-f} = M_0 - p g^T$, where $p = P_0^T f$ and $g = \sqrt{m}\,\Delta$. Its cross-product $M_{-f}^T M_{-f} = M_0^T M_0 + B S B^T$ is a symmetric rank-2 update with $B = [h, g]$, $h = M_0^T p$, and unconditionally nonsingular inverse coupling

$$S^{-1} = \begin{pmatrix} -\|p\|^2 & -1 \\ -1 & 0 \end{pmatrix}.$$

The resulting precision operator $A_{-f} = A_0 - E W_{\mathrm{cap}}^{-1} E^T$ ($E = A_0 B \in \mathbb{R}^{d \times 2}$) evaluates `energy`, `dimension`, `information`, and `seen` in $O(r^2 + d^2)$ time (reducing identically to the stock rank-1 formula whenever $f \in \mathrm{span}(P_0)$ and to $A_0$ whenever $p = 0$). Pilot block moments are assembled algebraically from fine children via the parallel-axis theorem in a single observation pass, preserving single-pass streamed/memory-mapped storage.

### 3. Two-phase hierarchical intra-pilot coarsening and exit-destination odds

Coarsening runs the exact same analytical interface test in two phases: first within split pilot blocks (collapsing spurious child sub-splits back into their pilot parent before cross-pilot bridges can over-merge adjacent clusters), then globally across all surviving blocks. In global coarsening, separate-origin log odds $B_1$ (`resolved`) are weighted by the conditional probability that a step leaving either endpoint traverses the tested contact $(i, j)$:

$$p_{\mathrm{dest}}(i, j) = \min\!\left(1,\; \frac{2 Q_{ij}}{\mathrm{ext}_i + \mathrm{ext}_j}\right),$$

which equals $1$ for any two halves of an isolated homogeneous population while cancelling shared-clade translation inflation between distinct rare subtypes abutting a multi-neighbor hub.

---

## v0.18.0 Engineering Additions: Projected-Chart & Dense-Factor Caching and Hard-Bounded Billion-Row Storage

1. **Bit-exact coarsening caches (`csrc/blocks.hpp`, `csrc/api_blocks.inc`, `src/fissure/_native/_stats.py`, `_support.py`):**
   - For rank-deficient high-dimensional matrices ($r < d$), `Measure` packs the subspace projection factor `RightFactor(axes)` once per table, `_Background` pre-lifts the contrast basis $V_0$ into ambient columns once (`lifted_upright`), and each block caches its projected scatter $C_b = V_0 A_b V_0^T$ (memory-bounded by the 256 MiB hold budget), updating merged unions algebraically via the parallel-axis identity $C_{A \cup B} = C_A + C_B + w (V_0 \Delta)(V_0 \Delta)^T$.
   - Held dense scatter matrices lazily cache their packed `RightFactor(dense)` once per block and parallelize sparse-against-dense inner products with dimension-aware granularity.
   - `normal_quantile` in `csrc/sweep.hpp` evaluates both tails symmetrically through $\min(p, 1-p)$ with one Halley step on $\operatorname{erfc}$.
2. **Spilled billion-row storage (`csrc/pages.hpp`, `csrc/rows.hpp`, `csrc/cover.hpp`, `src/fissure/_native/_core.py`, `_support.py`):**
   - External key-run sorting (`disk_keys` / `disk_order`), bit-packed `AtomMap` run indices, separated per-page canonical lookup tables, 1-byte `PilotChart` labels for $\le 256$ charts, spilled `_ComponentRows` membership and label assembly, an explicit $n < 2^{31}$ row guard, and cgroup-aware paged-child concurrency bounds (`3 × RowStore.capacity` per spilled child, capped at half of available memory) keep end-to-end memory bounded inside a hard 8 GiB limit on 40M–150M+ mapped tables without altering the mathematical estimator.
