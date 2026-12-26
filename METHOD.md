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

Write $N$ for the row count, $D$ for the input dimension, $d$ for the numerical affine rank and $n$ for the number of graph sites. One row is one observation. Repeated coordinates have one address with their full count. The only fit on a single support location has one group.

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

The approximation can mix two populations in one cell. No subsequent merge can undo that loss. Tests just below and above $C$ are useful, but cannot prove invariance to the capacity.

[Neighbour search](src/fissure/_knn.py) ranks by direct squared distance. Distances that rounding cannot tell apart form a tie shell, which enters the contacts as a whole, without a hash or a random order. A spatial index and coordinate boxes prune on strict inequality only. CUDA uses batched binary64 products, reorders a shortlist by direct distances and checks the gap to the next site against a forward-error estimate. These are ways to compute a neighbourhood, not separate clustering models.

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

A block may be open to all others together although each single contact is narrow: the level of one factor in a product of many has contacts with every other level. For a block $A$ of volume $V_A$, let $R_A$ be its resistance to all others, taken as one conductor, and $q_A$ the share of its steps that leave. What a walker from anywhere in the block covers inside of it until it leaves is

$$
\ell_A^2=R_AV_A\left(1-\frac{V_A}{V}\right)(1-q_A).
$$

In a product of independent factors that change equally often, this is **exactly twice** the variance $\mathrm{var}(A)$ inside a level of any factor. If a level has probability $p$ and one of $F$ factors is redrawn per step, the walk leaves after $F/(1-p)$ steps, and each of them adds $2/F$ times the variance of the other factors. The factor $1-V_A/V=1-p$ makes it exact.

A real group holds the walk longer. So does a crowd of rows that chance makes: $m$ rows where $m/t$ are expected have exits that resist $t$ times as well. A Poisson count of mean $m/t$ reaches $m$ at a price of $m(\log t-1+1/t)$ nats, and a table has $Nt/m$ places where $m/t$ rows are expected. The largest crowd that chance makes has

$$
m\left(\log t_m-1+\frac1{t_m}\right)=\log\frac{Nt_m}m .
$$

For eight of 10,000 rows $t=7.4$, for a thousand of them $1.07$. A single row is a crowd of any size. When no pair is joined by the direct contact rule above, every forest contact between two blocks $A,B$ that are **both** open ($\ell^2/(2\,\mathrm{var})\le t_m$, with $m$ the rows of the smaller block, since both meet at the same contact) is closed together in one sweep, and direct contact testing then resumes.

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
C=(1-\alpha_0)\frac{Y^T(I-cc^T)Y}{K-1},\quad A=v(vI+C)^{-1},
$$

$\alpha_0$ is the share of the squared scatter along the identity. Only the rest can be explained by the motion of other centres. Under $vI$, $\mathbb E[y^TAy/v]=\mathrm{tr}A$. A line along which the blocks have less than their share of variance, $\mathrm{lack}=\max(0,1-\hat\Delta^TW\hat\Delta/((a+b)v))$, first makes up for that. With the excess $x=\max(0,(y^TAy/v-(a+b)\,\mathrm{lack})/\mathrm{tr}A-1)$ and the information $\tfrac12\mathrm{tr}(A^2)$, the profiled likelihoods of a common scale and of a scale $1+x$ of its own differ by

$$
\mathcal E=\frac{\alpha_0}2\mathrm{tr}(A^2)\left[(a+b+1)\log\left(1+\frac x{a+b+1}\right)-\log(1+x)\right],\qquad
\xi=\frac{\log\left(1+\exp\left(\mathcal E-\log\binom{a+b}a\right)\right)}m .
$$

The binomial is the code length of the assignment of the rows. A thin singular decomposition of $Y$ gives $\mathrm{tr}A$, $\mathrm{tr}(A^2)$ and $y^TAy$ in the span of the motions without a new inverse for each pair.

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

At zero distance the ratio is one on exact matches and zero elsewhere. Sum by fitted label and normalize. The novelty score is $\sqrt{\sum_i d_i^2/\sum_i(\rho_i^2+s_i)}$. A confidence is the maximum leaf vote, not a calibrated probability. `predict(..., n_clusters=k)` maps the winning leaf through the same tree as `cut(k)`; beyond $K_{\rm fit}$ it sums the votes over the finer groups. A training row need not be its own nearest site after compression.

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

## Cost and numerical scope

* All fitting rows are used. Large inputs are read in tiles, with a packed sort key and then an integer order, an owner index and a label per observation (plus one compact `uint8`/`uint16` candidate label per observation when $M_{\rm cand}>K_{\rm fit}$, and the bounded site-level candidate labels and $(M_{\rm cand}-K_{\rm fit})\times 2$ join table when saving to AnnData). A dense floating-point input still costs $ND$ numbers. Sparse input uses CSR and densifies working tiles; conversion can also allocate memory. Streaming here means bounded work tables and repeated access to the input, not one pass over a non-seekable file.
* With $n$ sites the full neighbor search costs $O(n^2D)$. Above capacity, assigning $U$ distinct points to sites costs up to $O(UnD)$. Shared destinations take $O(nk^2)$ time and the graph takes $O(nk)$ space. An interval or line can have much wider neighborhoods than a high-dimensional cloud.
* For tall matrices, QR takes order $ND^2$ work in the usual regime where a tile has at least $D$ rows. Factoring the stacked triangular factor at each tile adds $O(D^3)$ per tile. For a short, wide matrix a rectangular SVD costs $O(N^2 D)$. Effective-rank reduction of wide inputs does not make a dense, very wide expression matrix inexpensive. For low-rank blocks ($r < d$), the model stores thin centered $r \times d$ factors rather than dense $d \times d$ matrices, bounding total scatter memory across the partition tree by $2Nd$ float64 entries (switching to dense $d \times d$ only once $r \ge d$).
* Spectral sweeps, coordinate moves and linear solves are data dependent. In particular, nearly degenerate modes may be slow; failure to converge is not a reason to report a different partition. Each successful contraction removes a block. Each connected pair solve uses sparse matrix products and a segment tree for contour areas. Fitting every group on its own reads each row once more per level of nesting. For $k_c$ disconnected components, Ward's final ordering can take $O(k_c^2D)$ time, with linear extra storage in $k_c$ apart from the component coordinates.
* A read-only memory-mapped float table on Linux is first arranged in page order in an unlinked temporary file of about its own size in `TMPDIR`, so that later passes read it sequentially. Without room for that file, FISSURE reads the caller's mapping directly, with the same result and more resident memory.
* Changing a row's position in the input does not change the intended measure. Translating the whole input and multiplying by a common positive scale cancel in the normalization. Multiplying the entire contact measure by a constant multiplies $M$ and $P$ by that constant and divides $R$ by it. Neither statement implies invariance to rescaling individual features. Lexicographic ties, finite precision and projected site selection can matter, including under rotations. Exact agreement on a set of devices or row permutations is an empirical result on that set.

The implementation uses finite tiling budgets for rows (32 MiB), tall QR (2 MiB) and accelerator scores (128 MiB). It chooses independent CPU tasks and tile widths for locality. A prefetch of about $p\sqrt p$ neighbors is an allocation estimate: if the fitted width is larger the search is repeated. No such tiling parameter selects or suppresses a population. In contrast, **the packed capacity can change a partition**, as can the empirical bandwidth, search objective, quadrature rule and the assumptions of the merge rule. They are part of the method. Zero tuning knobs does not mean a unique estimator follows from first principles.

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
