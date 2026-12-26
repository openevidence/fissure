// Induced heat-content geometry of adjacent pairs of blocks.
//
// The contact graph is arranged once so that every proposal is a contiguous
// range of sites. A block is a set of proposals, a pair is two disjoint sets,
// and the induced graph of a pair is never copied: a vector that vanishes
// outside the pair restricts every product by itself.
//
// With site variances v the energy and the variation of a contact are w / s
// and w / sqrt(s), s = (v_i + v_j) / 2.
#pragma once
#include "moving.hpp"
#include "heat.hpp"

namespace fissure {

struct Arrangement {
  i64 n = 0, k = 0;
  double uncertainty = 0.0;
  Buffer<i64> start;       // sites of every proposal
  Buffer<i64> ptr;
  Buffer<u16> col;
  Buffer<double> energy, contact_area;
  Buffer<double> v;
  Buffer<double> rows;     // observations at every site
  // Sums of the contacts of every site with every proposal it touches.
  Buffer<i64> near;
  Buffer<u16> block;
  Buffer<double> weight, heat, area;
  std::vector<double> flow;  // energy between proposals, k x k

  Arrangement(const Csr& g, const double* variance, const i64* count, const i32* label, i64 blocks, int threads) : n(g.n), k(blocks) {
    start.reset(k + 1);
    for (i64 i = 0; i < n; ++i) ++start[label[i] + 1];
    for (i64 b = 0; b < k; ++b) start[b + 1] += start[b];
    Buffer<u16> from(n), to(n);
    {
      std::vector<i64> at(start.data(), start.data() + k);
      for (i64 i = 0; i < n; ++i) {
        const i64 t = at[static_cast<std::size_t>(label[i])]++;
        from[t] = static_cast<u16>(i);
        to[i] = static_cast<u16>(t);
      }
    }
    v.reset(n);
    rows.reset(n);
    ptr.reset(n + 1);
    near.reset(n + 1);
    for (i64 t = 0; t < n; ++t) {
      v[t] = variance[from[t]];
      rows[t] = static_cast<double>(count[from[t]]);
      ptr[t + 1] = ptr[t] + g.ptr[from[t] + 1] - g.ptr[from[t]];
    }
    col.reset(std::max<i64>(1, ptr[n]));
    contact_area.reset(std::max<i64>(1, ptr[n]));
    energy.reset(std::max<i64>(1, ptr[n]));
    std::vector<u16> home(static_cast<std::size_t>(n));
    for (i64 b = 0; b < k; ++b) {
      for (i64 t = start[b]; t < start[b + 1]; ++t) home[static_cast<std::size_t>(t)] = static_cast<u16>(b);
    }
    // Two passes over the sorted rows: count the proposals, then sum over them.
    parallel_for(n, 256, threads, [&](i64 a, i64 b, int) {
      std::vector<std::pair<u16, double>> row;
      for (i64 t = a; t < b; ++t) {
        row.clear();
        for (i64 p = g.ptr[from[t]]; p < g.ptr[from[t] + 1]; ++p) row.emplace_back(to[g.col[p]], g.w[p]);
        std::sort(row.begin(), row.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
        i64 at = ptr[t], groups = 0;
        i32 last = -1;
        for (const auto& [j, w] : row) {
          col[at] = j;
          energy[at++] = w / (0.5 * (v[t] + v[j]));
          groups += home[j] != last;
          last = home[j];
        }
        near[t + 1] = groups;
      }
    });
    for (i64 t = 0; t < n; ++t) near[t + 1] += near[t];
    block.reset(std::max<i64>(1, near[n]));
    weight.reset(std::max<i64>(1, near[n]));
    heat.reset(std::max<i64>(1, near[n]));
    area.reset(std::max<i64>(1, near[n]));
    parallel_for(n, 1024, threads, [&](i64 a, i64 b, int) {
      for (i64 t = a; t < b; ++t) {
        i64 at = near[t] - 1;
        i32 last = -1;
        for (i64 p = ptr[t]; p < ptr[t + 1]; ++p) {
          const double s = 0.5 * (v[t] + v[col[p]]), e = energy[p];
          if (home[col[p]] != last) block[++at] = static_cast<u16>(last = home[col[p]]);
          weight[at] += e * s;
          heat[at] += e;
          contact_area[p] = e * std::sqrt(s);
          area[at] += contact_area[p];
        }
      }
    });
    double total_area = 0.0;
    for (i64 j = 0; j < near[n]; ++j) total_area += area[j];
    uncertainty = 4.0 * kEps * (ptr[n] + 4 * n + 16) * total_area;
    flow.assign(static_cast<std::size_t>(k * k), 0.0);
    parallel_for(k, 1, threads, [&](i64 a, i64 b, int) {
      for (i64 t = start[a]; t < start[b]; ++t) {
        for (i64 q = near[t]; q < near[t + 1]; ++q) flow[static_cast<std::size_t>(a * k + block[q])] += heat[q];
      }
    });
  }

  i64 contacts(i64 b) const { return ptr[start[b + 1]] - ptr[start[b]]; }
};

struct PairGeometry {
  double residual;     // boundary conductance times resistance, minus one
  double conductance;  // energy crossing the boundary
  double perimeter;    // width of the passage per unit of transported charge
  double mass;         // harmonic volume of the pair
};

class Pair {
 public:
  explicit Pair(const Arrangement& g, DeviceSystem* device = nullptr)
      : device_(device), g_(g), wide_(g.n), rank_(g.n), side_(static_cast<std::size_t>(g.k), 0) {
    rank_.fill(-1);
  }

  // Everything about one pair happens in one session of one team. Sums run
  // over fixed segments of rows and are added in order by every member, so no
  // result depends on how many members there are.
  PairGeometry evaluate(const i32* left, i64 lefts, const i32* right, i64 rights, int threads) {
    plan(left, lefts, right, rights);
    alone_ = false;
    return measure(threads);
  }

  // One block against all others that conduct, taken together as one conductor
  // without end. The walk starts anywhere in the block and leaves through its
  // contacts with them; what lies beyond the mouth does not matter.
  PairGeometry mouth(const i32* block, i64 blocks, const u8* conducts, int threads) {
    plan(block, blocks, nullptr, 0);
    for (i64 b = 0; b < g_.k; ++b) {
      if (conducts[b] && !side_[static_cast<std::size_t>(b)]) side_[static_cast<std::size_t>(b)] = 2;
    }
    alone_ = true;
    return measure(threads);
  }

 private:
  friend class Solver;
  friend class DeviceSystem;
  PairGeometry measure(int threads) {
    PairGeometry out = setup(threads);
    // No helper needs to spin on a barrier during a device solve. All are
    // free to serve other graphs. The continuation can take a new team:
    // its reduction order depends only on the segments, never the workers.
    if (submit_) {
      out.residual = device_->solve(n_, pieces_, segment_, conductance_, tolerance_, null_column_, heat_, rho_, coarse_, root_.data(),
                                    inverse_.data(), column_.data(), p_.data(), r_.data(), wide_.data(), x_.data());
    }
    return finish(threads, out);
  }
  PairGeometry setup(int threads) {
    PairGeometry out{};
    lost_ = false;
    submit_ = false;
    Pool::instance().team(threads, [&](int rank, int size, Barrier& barrier) {
      const auto [begin, end] = share(load_, rank, size);
      const Member me{rank, begin, end, barrier};
      const double mass = gather(me);
      const double value = solve(me);
      if (!rank) out = {value, conductance_, 0.0, mass};
    });
    if (lost_) throw std::domain_error("The connected diffusion operator lost positive curvature.");
    return out;
  }
  PairGeometry finish(int threads, PairGeometry out) {
    if (alone_) {  // no passage to measure
      for (const Segment& e : segment_) std::fill(wide_.data() + e.base + e.lo, wide_.data() + e.base + e.hi, 0.0);
      std::fill(side_.begin(), side_.end(), u8{0});
      return out;
    }
    Pool::instance().team(threads, [&](int rank, int size, Barrier& barrier) {
      const auto [begin, end] = share(load_, rank, size);
      const Member me{rank, begin, end, barrier};
      voltage(me);
      const double perimeter = contour(me, out.mass, 1.0 + out.residual);
      if (!rank) out.perimeter = perimeter;
    });
    if (error_) std::rethrow_exception(error_);
    std::fill(side_.begin(), side_.end(), u8{0});
    return out;
  }

  struct Segment {  // rows [lo, hi) of one proposal; row t is site base + t
    i64 lo, hi, base;
    i32 piece, side;
  };
  struct Member {
    int rank;
    i64 begin, end;  // its segments
    Barrier& barrier;
  };
  static constexpr i64 kRows = 256;
  static constexpr i64 kSums = 7;

  void plan(const i32* left, i64 lefts, const i32* right, i64 rights) {
    pieces_ = lefts + rights;
    lefts_ = lefts;
    piece_.assign(left, left + lefts);
    piece_.insert(piece_.end(), right, right + rights);
    segment_.clear();
    load_.assign(1, 0);
    n_ = 0;
    for (i64 b = 0; b < pieces_; ++b) {
      const i64 first = g_.start[piece_[b]], last = g_.start[piece_[b] + 1];
      side_[static_cast<std::size_t>(piece_[b])] = b < lefts ? 1 : 2;
      for (i64 i = first; i < last; i += kRows) {
        const i64 end = std::min(last, i + kRows);
        segment_.push_back({n_ + i - first, n_ + end - first, first - n_, static_cast<i32>(b), b >= lefts});
        load_.push_back(load_.back() + g_.ptr[end] - g_.ptr[i]);
      }
      n_ += last - first;
    }
    const std::size_t n = static_cast<std::size_t>(n_);
    if (root_.size() < n) {
      for (auto* x : {&volume_, &current_, &boundary_, &root_, &inverse_, &column_, &r_, &p_, &s_, &x_}) x->resize(n);
      order_.resize(n);
      other_.resize(n);
    }
    sums_[0].resize(segment_.size());
    sums_[1].resize(segment_.size());
    lift_.assign(static_cast<std::size_t>(pieces_), 0.0);
  }

  template <class F>
  void each(const Member& me, F&& f) {
    for (i64 q = me.begin; q < me.end; ++q) f(segment_[static_cast<std::size_t>(q)], q);
  }
  // Totals of one quantity over each side.
  std::array<double, 2> by_side(int which, int c) const {
    std::array<double, 2> t{};
    for (std::size_t q = 0; q < segment_.size(); ++q) t[static_cast<std::size_t>(segment_[q].side)] += sums_[which][q][static_cast<std::size_t>(c)];
    return t;
  }
  double over_all(int which, int c) const {
    double t = 0.0;
    for (const auto& s : sums_[which]) t += s[static_cast<std::size_t>(c)];
    return t;
  }

  // Volumes, degrees and boundary contacts from the site-to-proposal sums.
  double gather(const Member& me) {
    each(me, [&](const Segment& e, i64 q) {
      std::array<double, kSums> t{};
      for (i64 row = e.lo; row < e.hi; ++row) {
        const i64 i = e.base + row;
        double volume = 0.0, total = 0.0, across = 0.0, area = 0.0, passed = 0.0;
        for (i64 c = g_.near[i]; c < g_.near[i + 1]; ++c) {
          const u8 part = side_[g_.block[c]];
          if (!part) continue;
          volume += g_.weight[c];
          total += g_.heat[c];
          if (part == e.side + 1) continue;
          across += g_.heat[c];
          area += g_.area[c];
          passed += g_.weight[c];
        }
        volume_[row] = volume;
        s_[row] = total;
        boundary_[row] = across;
        t[0] += volume;
        t[1] += total;
        t[2] += across;
        t[3] += area;
        t[4] += passed;
        t[5] += passed * passed / g_.rows[i];
        t[6] += g_.rows[i];
      }
      sums_[0][static_cast<std::size_t>(q)] = t;
    });
    me.barrier.wait();
    const auto volume = by_side(0, 0), heat = by_side(0, 1);
    const double conductance = by_side(0, 2)[0];
    if (!me.rank) {
      heat_ = {heat[0], alone_ ? 1.0 : heat[1]};
      conductance_ = conductance;
      cut_ = by_side(0, 3)[0];
      // As many rows as set the passage, to first order in each of them.
      const double passed = by_side(0, 4)[0];
      crossing_ = passed * passed / over_all(0, 5);
      rows_ = over_all(0, 6);
      coarsen();
    }
    const double root = std::sqrt(conductance);
    each(me, [&](const Segment& e, i64) {
      const double sign = e.side ? -1.0 : 1.0, charge = sign / volume[static_cast<std::size_t>(e.side)];
      for (i64 t = e.lo; t < e.hi; ++t) {
        root_[t] = std::sqrt(s_[t]);
        inverse_[t] = 1.0 / root_[t];
        boundary_[t] = sign * boundary_[t] / conductance;
        current_[t] = volume_[t] * charge;
        column_[t] = (boundary_[t] * root) * inverse_[t];
      }
    });
    me.barrier.wait();
    return alone_ ? volume[0] : volume[0] * volume[1] / (volume[0] + volume[1]);
  }

  // Soft modes of a merged block are nearly constant on its proposals. In
  // scaled coordinates their span Z has the orthonormal basis sqrt(d_i / D_b),
  // and the operator restricted to it is
  //   G = I - F / sqrt(D D') - u u',   u_b = +-(energy to the other side) / sqrt(C D_b).
  // The correction r -> r + Z G^+ Z' r is exact on Z and leaves the null
  // directions (one constant per side, both inside Z) alone.
  void coarsen() {
    coarse_.clear();
    if (lefts_ <= 1 && pieces_ - lefts_ <= 1) return;
    const std::size_t m = static_cast<std::size_t>(pieces_);
    std::vector<double> degree(m, 0.0), across(m, 0.0), g(m * m);
    auto side = [&](std::size_t a) { return static_cast<i64>(a) >= lefts_; };
    for (std::size_t a = 0; a < m; ++a) {
      const double* flow = g_.flow.data() + piece_[a] * g_.k;
      for (std::size_t b = 0; b < m; ++b) g[a * m + b] = flow[piece_[b]];
      for (i64 b = 0; b < g_.k; ++b) {
        const u8 part = side_[static_cast<std::size_t>(b)];
        if (!part) continue;
        degree[a] += flow[b];
        if (part != (side(a) ? 2 : 1)) across[a] += flow[b];
      }
    }
    for (std::size_t a = 0; a < m; ++a) {
      for (std::size_t b = 0; b < m; ++b) {
        const bool same = side(a) == side(b);
        const double root = std::sqrt(degree[a] * degree[b]);
        double lap = -g[a * m + b] / root;
        if (a == b) {
          double off = 0.0;
          const double* flow = g_.flow.data() + piece_[a] * g_.k;
          for (i64 k = 0; k < g_.k; ++k) {
            if (k != piece_[a] && side_[static_cast<std::size_t>(k)]) off += flow[k];
          }
          lap = off / degree[a];
        }
        double v = lap - (same ? 1.0 : -1.0) * across[a] * across[b] / (conductance_ * root);
        // Fill the null directions with ones so that G has an inverse.
        if (same) v += root / heat_[side(a)];
        g[a * m + b] = v;
      }
    }
    // Gauss-Jordan on a positive definite matrix; no pivoting is needed.
    for (std::size_t c = 0; c < m; ++c) {
      const double pivot = 1.0 / g[c * m + c];
      g[c * m + c] = 1.0;
      for (std::size_t b = 0; b < m; ++b) g[c * m + b] *= pivot;
      for (std::size_t a = 0; a < m; ++a) {
        if (a == c) continue;
        const double f = g[a * m + c];
        g[a * m + c] = 0.0;
        for (std::size_t b = 0; b < m; ++b) g[a * m + b] -= f * g[c * m + b];
      }
    }
    // Stored between unscaled sums: Z' r = (sum of root r) / sqrt(D_b).
    for (std::size_t a = 0; a < m; ++a) {
      for (std::size_t b = 0; b < m; ++b) {
        const double root = std::sqrt(degree[a] * degree[b]);
        if (side(a) == side(b)) g[a * m + b] -= root / heat_[side(a)];
        g[a * m + b] /= root;
      }
    }
    coarse_ = std::move(g);
  }

  // Coefficients of the correction from the sums of root * r over segments;
  // returns its energy with the residual.
  double correct(int which, int c, std::vector<double>& t, std::vector<double>& y) const {
    if (coarse_.empty()) return 0.0;
    std::fill(t.begin(), t.end(), 0.0);
    for (std::size_t q = 0; q < segment_.size(); ++q) t[static_cast<std::size_t>(segment_[q].piece)] += sums_[which][q][static_cast<std::size_t>(c)];
    double energy = 0.0;
    for (i64 b = 0; b < pieces_; ++b) {
      y[static_cast<std::size_t>(b)] = dot(coarse_.data() + b * pieces_, t.data(), pieces_);
      energy += y[static_cast<std::size_t>(b)] * t[static_cast<std::size_t>(b)];
    }
    return energy;
  }

  // Unit-current problem with the voltage jump along the boundary eliminated:
  //   (L - a a' / C) z = g - a / C,   C R = 1 + C (g - a / C)' z,
  // by conjugate gradients in degree-scaled coordinates, orthogonal to the two
  // block constants. A cut far below machine precision stays explicit.
  double solve(const Member& me) {
    double *p = p_.data(), *r = r_.data(), *s = s_.data(), *x = x_.data(), *wide = wide_.data();
    const double *root = root_.data(), *inverse = inverse_.data(), *column = column_.data();
    std::vector<double> t(static_cast<std::size_t>(pieces_)), y(static_cast<std::size_t>(pieces_), 0.0);
    auto put = [](std::array<double, kSums>& to, double a, double b, double c) { to[0] = a, to[1] = b, to[2] = c; };
    const std::array<double, 2> heat = heat_;

    each(me, [&](const Segment& e, i64 q) {
      double size = 0.0;
      for (i64 i = e.lo; i < e.hi; ++i) {
        const double in = inverse[i] * current_[i], out = inverse[i] * boundary_[i];
        r[i] = in - out;
        size += in * in + out * out;
      }
      put(sums_[0][static_cast<std::size_t>(q)], dot(root + e.lo, r + e.lo, e.hi - e.lo), dot(column + e.lo, root + e.lo, e.hi - e.lo), size);
    });
    me.barrier.wait();
    // Along the null direction of one side, sqrt(d_i / D), a vector has the
    // component (sum of root * vector) / D times root.
    const std::array<double, 2> excess = by_side(0, 0), null_column = by_side(0, 1);
    const double size = over_all(0, 2);
    each(me, [&](const Segment& e, i64 q) {
      const double c = excess[static_cast<std::size_t>(e.side)] / heat[static_cast<std::size_t>(e.side)];
      for (i64 i = e.lo; i < e.hi; ++i) {
        r[i] -= root[i] * c;
        p[i] = x[i] = 0.0;
      }
      put(sums_[1][static_cast<std::size_t>(q)], dot(r + e.lo, r + e.lo, e.hi - e.lo), dot(root + e.lo, r + e.lo, e.hi - e.lo), 0.0);
    });
    me.barrier.wait();
    double rr = over_all(1, 0);
    // The right side is a difference, known to the rounding of its two terms.
    // Between single sites it vanishes: all the resistance is their contact.
    const double tolerance = kEps * std::max(rr, kEps * size);
    double rho = rr + correct(1, 1, t, y);  // energy of the corrected residual
    auto advance = [&](double keep, const std::array<double, 2>& drift) {
      each(me, [&](const Segment& e, i64) {
        const double c = drift[static_cast<std::size_t>(e.side)] / heat[static_cast<std::size_t>(e.side)], lift = y[static_cast<std::size_t>(e.piece)];
        double* out = wide + e.base;
        for (i64 i = e.lo; i < e.hi; ++i) {
          r[i] -= root[i] * c;
          p[i] = r[i] + root[i] * lift + keep * p[i];
          out[i] = inverse[i] * p[i];
        }
      });
      me.barrier.wait();
    };
    advance(0.0, {0.0, 0.0});

    double value = 0.0;
    const bool on_device = rr > tolerance && device_ && device_->fits(pieces_, static_cast<i64>(segment_.size()), load_.back());
    if (on_device) {
      if (!me.rank) {
        submit_ = true;
        tolerance_ = tolerance;
        null_column_ = null_column;
        rho_ = rho;
      }
      return 0.0;
    }
    while (rr > tolerance) {
      each(me, [&](const Segment& e, i64 q) {
        for (i64 i = e.lo; i < e.hi; ++i) {
          const i64 at = g_.ptr[e.base + i];
          s[i] = p[i] - inverse[i] * gather_dot(g_.energy.data() + at, g_.col.data() + at, wide, g_.ptr[e.base + i + 1] - at);
        }
        put(sums_[0][static_cast<std::size_t>(q)], dot(column + e.lo, p + e.lo, e.hi - e.lo), dot(p + e.lo, s + e.lo, e.hi - e.lo), dot(root + e.lo, s + e.lo, e.hi - e.lo));
      });
      me.barrier.wait();
      const double along = over_all(0, 0);
      // p has no component along the null directions, so projecting the
      // product leaves its energy unchanged.
      const double curvature = over_all(0, 1) - along * along;
      const std::array<double, 2> leak = by_side(0, 2);
      if (!(curvature > 0.0)) {
        if (!me.rank) lost_ = true;
        me.barrier.wait();
        break;
      }
      const double step = rho / curvature;
      each(me, [&](const Segment& e, i64 q) {
        const std::size_t h = static_cast<std::size_t>(e.side);
        const double c = (leak[h] - along * null_column[h]) / heat[h];
        for (i64 i = e.lo; i < e.hi; ++i) {
          x[i] += step * p[i];
          r[i] -= step * (s[i] - column[i] * along - root[i] * c);
        }
        put(sums_[1][static_cast<std::size_t>(q)], dot(r + e.lo, r + e.lo, e.hi - e.lo), dot(root + e.lo, r + e.lo, e.hi - e.lo), 0.0);
      });
      me.barrier.wait();
      const std::array<double, 2> drift = by_side(1, 1);
      value += conductance_ * step * rho;
      rr = over_all(1, 0) - drift[0] * drift[0] / heat[0] - drift[1] * drift[1] / heat[1];
      const double energy = rr + correct(1, 1, t, y);
      advance(energy / rho, drift);
      rho = energy;
    }
    return value;
  }

  void voltage(const Member& me) {
    double* wide = wide_.data();
    double* x = x_.data();
    const double* inverse = inverse_.data();
    // Voltages in units of 1 / C; one global constant is free.
    each(me, [&](const Segment& e, i64 q) {
      double jump = 0.0;
      for (i64 i = e.lo; i < e.hi; ++i) {
        wide[e.base + i] = 0.0;
        x[i] = x[i] * inverse[i] * conductance_;
        jump += boundary_[i] * x[i];
      }
      sums_[0][static_cast<std::size_t>(q)][0] = jump;
    });
    me.barrier.wait();
    const double jump = over_all(0, 0);
    each(me, [&](const Segment& e, i64) {
      if (e.side) return;
      for (i64 i = e.lo; i < e.hi; ++i) x[i] += 1.0 - jump;
    });
    me.barrier.wait();
  }

  // Unit injection has contrast F across each voltage level. F^2 times the
  // squared correlation with the original indicator discounts a small spurious
  // contour; the input boundary, where both are one, joins the minimisation.
  // The passage is as wide as its mean contour, unless the rows that cross it
  // support that it is as narrow as its thinnest one, over the mean share of
  // the current that all contours carry. These m rows would be m u, with u =
  // mean / thin, under the first reading. A Poisson count tells the two apart
  // by m (u - 1 - log u) nats, against the n / (m u) places at which a gap
  // can appear by chance: regions that should hold as many rows. The log width
  // is the mean under these odds.
  //
  // No passage is narrower than its thinnest contour. Where the mean one is,
  // the sides themselves thin out, as the arms of a heavy-tailed cloud do.
  double passage(double thinnest, double share, double mean) const {
    if (!(thinnest < mean)) return thinnest;
    const double thin = thinnest / share;
    if (!(thin < mean)) return mean;
    if (!(thin > 0.0)) return thin;
    const double gap = std::log(mean) - std::log(thin), places = std::max(1.0, rows_ / crossing_ * std::exp(-gap));
    const double doubt = places * std::exp(crossing_ * (gap - std::expm1(gap)));
    return thin * std::exp(gap * (doubt / (1.0 + doubt)));
  }

  // At a single level t the reference's nonnegative decomposition has
  // four terms. Compute the three local terms in their prescribed orders.
  // The fourth arrives as an unordered list of straddling edges.
  double exact_level(i64 t) {
    const i64 q = t / kSpan, lo = q * kSpan, hi = std::min(n_, lo + kSpan);
    double inner = 0.0, tail = 0.0, head = 0.0;
    for (i64 i = lo; i <= t; ++i) {
      const i64 u = site_of(i);
      double row = 0.0;
      for (i64 p = g_.ptr[u]; p < g_.ptr[u + 1]; ++p) {
        const i64 j = rank_[g_.col[p]];
        if (j <= t) continue;
        if (j < hi) inner += g_.contact_area[p];
        else row += g_.contact_area[p];
      }
      tail += row;
    }
    for (i64 i = hi; i-- > t + 1;) {
      const i64 u = site_of(i);
      double row = 0.0;
      for (i64 p = g_.ptr[u]; p < g_.ptr[u + 1]; ++p) {
        const i64 j = rank_[g_.col[p]];
        if (j >= 0 && j < lo) row += g_.contact_area[p];
      }
      head += row;
    }
    std::sort(across_.begin(), across_.end());
    for (u64 key : across_) {
      const i64 a = (key >> 32) / kSpan, p = static_cast<u32>(key);
      const i64 b = rank_[g_.col[p]] / kSpan;
      between_[a * spans_ + b] += g_.contact_area[p];
    }
    double over = 0.0;
    for (i64 a = 0; a < q; ++a) {
      double beyond = 0.0;
      for (i64 b = spans_; b-- > q + 1;) beyond += between_[a * spans_ + b];
      over += beyond;
    }
    return ((inner + tail) + head) + over;
  }

  // For a symmetric graph the signed flux leaving a prefix equals its cut
  // area. Both sums see at most E+4n+16 additions along any path. In
  // binary64 their errors are each <= D*epsilon times the absolute mass,
  // with D below 2^33. Twice the combined error also covers rounding of
  // that mass and of the two endpoints. Use this only for exclusion.
  bool focus(const double* level, const double* charge, const double* weight, double mass, double resistance) {
    if (!std::isnormal(g_.uncertainty)) return false;
    if (!device_->flux(g_, n_, rank_.data(), s_.data(), -1, across_)) return false;
    double* suffix = column_.data();
    double back = 0.0;
    for (i64 t = n_ - 1; t-- > 0;) suffix[t] = back += weight[t + 1];
    double carried = 0.0, transported = 0.0, prefix = 0.0, area = 0.0, upper = cut_, swept = 0.0, work = 0.0;
    for (i64 t = 0; t + 1 < n_; ++t) {
      area += s_[t];
      carried += charge[t];
      prefix += weight[t];
      const double width = level[t + 1] - level[t], square = carried * carried, spent = std::abs(carried) * width;
      transported += square * width;
      swept += area * spent;
      work += spent;
      const double alignment = square * square * mass / (suffix[t] / (1.0 + suffix[t] / prefix));
      inverse_[t] = kInf;
      if (width > 0.0 && alignment > 0.0) {
        x_[t] = alignment;
        upper = std::min(upper, (area + g_.uncertainty) / alignment);
        inverse_[t] = std::max(0.0, area - g_.uncertainty) / alignment;
      }
    }
    i64 selected = -1;
    for (i64 t = 0; t + 1 < n_; ++t)
      if (inverse_[t] < cut_ && inverse_[t] <= upper) {
        if (selected >= 0) return false;
        selected = t;
      }
    double best = cut_;
    if (selected >= 0) {
      const i64 lo = selected / kSpan * kSpan;
      across_.clear();
      if (lo && lo + kSpan < n_ && !device_->flux(g_, n_, rank_.data(), nullptr, static_cast<int>(lo), across_)) return false;
      best = std::min(best, exact_level(selected) / x_[selected]);
    }
    focused_ = passage(best, transported / resistance, swept / work);
    return true;
  }

  double contour(const Member& me, double mass, double resistance) {
    if (!me.rank) {
      spans_ = (n_ + kSpan - 1) / kSpan;
      std::pair<u64, i32>*from = order_.data(), *to = other_.data();
      sort_values(x_.data(), n_, from, to);
      if (from != order_.data()) order_.swap(other_);
      between_.assign(static_cast<std::size_t>(spans_ * spans_), 0.0);
      next_.store(0, std::memory_order_relaxed);
    }
    me.barrier.wait();
    // Bring voltages, currents and volumes into order, and rank every site.
    double *level = r_.data(), *charge = p_.data(), *weight = root_.data();
    each(me, [&](const Segment& e, i64) {
      for (i64 t = e.lo; t < e.hi; ++t) {
        const i64 row = order_[t].second;
        level[t] = x_[row];
        charge[t] = current_[row];
        weight[t] = volume_[row];
      }
      for (i64 row = e.lo; row < e.hi; ++row) inverse_[row] = static_cast<double>(e.base + row);
    });
    me.barrier.wait();
    each(me, [&](const Segment& e, i64) {
      for (i64 t = e.lo; t < e.hi; ++t) {
        site_of(t) = static_cast<i32>(inverse_[order_[t].second]);
        rank_[site_of(t)] = static_cast<i32>(t);
      }
    });
    me.barrier.wait();
    if (!me.rank) {
      focused_ok_ = remote_ = false;
      error_ = nullptr;
      if (device_ && load_.back() >= kRows * kRows * 4) {
        try {
          focused_ok_ = focus(level, charge, weight, mass, resistance);
          if (focused_ok_) remote_ = true;
          else remote_ = device_->cuts(g_, n_, rank_.data(), s_.data(), between_.data());
        } catch (const std::bad_alloc&) {
        } catch (...) {
          error_ = std::current_exception();
        }
      }
    }
    me.barrier.wait();
    if (!remote_)
      for (i64 q; (q = next_.fetch_add(1, std::memory_order_relaxed)) < spans_;) span(q);
    me.barrier.wait();
    each(me, [&](const Segment& e, i64) {
      for (i64 row = e.lo; row < e.hi; ++row) rank_[e.base + row] = -1;
    });
    me.barrier.wait();
    if (me.rank) return 0.0;
    if (focused_ok_) return focused_;

    // Contacts from spans before q to spans after q.
    std::vector<double> over(static_cast<std::size_t>(spans_), 0.0);
    auto pass = [&](const double* from, i64 after) {
      double beyond = 0.0;
      for (i64 q = spans_; q-- > after;) {
        over[static_cast<std::size_t>(q)] += beyond;
        beyond += from[q];
      }
    };
    for (i64 a = 0; a < spans_; ++a) pass(between_.data() + a * spans_, a + 1);
    double* suffix = column_.data();
    double behind = 0.0, carried = 0.0, transported = 0.0, prefix = 0.0, best = cut_, swept = 0.0, work = 0.0;
    for (i64 t = n_ - 1; t-- > 0;) suffix[t] = behind += weight[t + 1];
    for (i64 t = 0; t + 1 < n_; ++t) {
      carried += charge[t];
      prefix += weight[t];
      const double width = level[t + 1] - level[t], square = carried * carried, spent = std::abs(carried) * width;
      const double area = s_[t] + over[static_cast<std::size_t>(t / kSpan)];
      transported += square * width;
      swept += area * spent;
      work += spent;
      const double alignment = square * square * mass / (suffix[t] / (1.0 + suffix[t] / prefix));
      if (width > 0.0 && alignment > 0.0) best = std::min(best, area / alignment);
    }
    return passage(best, transported / resistance, swept / work);
  }

  // Area of every prefix cut, from positive sums only: a contact between ranks
  // i < j covers the cuts [i, j). Divide ranks into spans. The contact covers
  // the rest of i's span, the start of j's span and all spans between; each of
  // the three is summed by the span that owns it, so no large sums are ever
  // subtracted and no two threads write the same place.
  void span(i64 q) {
    const double* v = g_.v.data();
    const i64 lo = q * kSpan, hi = std::min(n_, lo + kSpan);
    double inner[kSpan] = {}, tail[kSpan] = {}, head[kSpan] = {};
    double* row = between_.data() + q * spans_;
    for (i64 i = lo; i < hi; ++i) {
      const i64 u = site_of(i);
      for (i64 p = g_.ptr[u]; p < g_.ptr[u + 1]; ++p) {
        const i64 j = rank_[g_.col[p]];
        if (j < 0 || (j >= lo && j <= i)) continue;
        const double c = g_.energy[p] * std::sqrt(0.5 * (v[u] + v[g_.col[p]]));
        if (j < lo) {
          head[i - lo] += c;
        } else if (j < hi) {
          for (i64 t = i - lo; t < j - lo; ++t) inner[t] += c;
        } else {
          tail[i - lo] += c;
          row[j / kSpan] += c;
        }
      }
    }
    double run = 0.0;
    for (i64 t = 0; t < hi - lo; ++t) {
      run += tail[t];
      s_[lo + t] = inner[t] + run;
    }
    run = 0.0;
    for (i64 t = hi - lo; t-- > 0;) {
      s_[lo + t] += run;
      run += head[t];
    }
  }
  i32& site_of(i64 rank) { return order_[static_cast<std::size_t>(rank)].second; }

  static constexpr i64 kSpan = 256;
  bool focused_ok_ = false;
  double focused_ = 0.0;
  std::vector<u64> across_;
  bool remote_ = false;
  std::exception_ptr error_;
  std::vector<double> trial_;
  DeviceSystem* device_;
  bool submit_ = false;
  double tolerance_ = 0.0, rho_ = 0.0;
  std::array<double, 2> null_column_{};
  const Arrangement& g_;
  Buffer<double> wide_;  // the only vectors indexed by site
  Buffer<i32> rank_;
  std::vector<u8> side_;
  i64 n_ = 0, pieces_ = 0, lefts_ = 0, spans_ = 0;
  bool lost_ = false, alone_ = false;
  double conductance_ = 0.0, cut_ = 0.0, crossing_ = 0.0, rows_ = 0.0;
  std::array<double, 2> heat_{};
  std::atomic<i64> next_{0};
  std::vector<i32> piece_;
  std::vector<Segment> segment_;
  std::vector<i64> load_;
  std::vector<std::array<double, kSums>> sums_[2];
  std::vector<double> coarse_, lift_;
  std::vector<double> volume_, current_, boundary_, root_, inverse_, column_, r_, p_, s_, x_, between_;
  std::vector<std::pair<u64, i32>> order_, other_;
};

// The arranged graph and the scratch of every thread that works on it.
class Solver {
 public:
  Solver(const Csr& g, const double* v, const i64* count, const i32* label, i64 k, int threads, bool device = false)
      : graph_(g, v, count, label, k, threads) {
    if (device) {
      if (Gpu* gpu = Gpu::get()) {
        try {
          device_ = std::make_unique<DeviceSystem>(*gpu, graph_);
        } catch (const std::bad_alloc&) {
          // Another use of the device can leave too little room for the graph.
        }
      }
    }
  }

  // Pair q has the blocks start[2q] to start[2q + 1] on its left, those up to
  // start[2q + 2] on its right.
  void pairs(i64 count, const i64* start, const i32* blocks, double* out, int threads) {
    const int width = static_cast<int>(std::min<i64>(count, DeviceSystem::kWave));
    if (width > 1 && device_ && device_->reserve(width)) {
      if (static_cast<int>(pair_.size()) < width) pair_.resize(width);
      Pair* batch[DeviceSystem::kWave];
      PairGeometry value[DeviceSystem::kWave];
      for (int i = 0; i < width; ++i) {
        if (!pair_[i]) pair_[i] = std::make_unique<Pair>(graph_, device_.get());
        batch[i] = pair_[i].get();
      }
      for (i64 base = 0; base < count; base += width) {
        const int have = static_cast<int>(std::min<i64>(width, count - base));
        const int helpers = std::max(1, threads / have);
        parallel_for(have, 1, threads, [&](i64 i, i64, int) {
          const i64* a = start + 2 * (base + i);
          Pair& b = *batch[i];
          b.plan(blocks + a[0], a[1] - a[0], blocks + a[1], a[2] - a[1]);
          b.alone_ = false;
          value[i] = b.setup(helpers);
        });
        device_->many(batch, have, value);
        parallel_for(have, 1, threads, [&](i64 i, i64, int) {
          const PairGeometry r = batch[i]->finish(helpers, value[i]);
          const double result[4] = {r.residual, r.conductance, r.perimeter, r.mass};
          std::copy_n(result, 4, out + 4 * (base + i));
        });
      }
      return;
    }
    each(count, 2, start, blocks, out, threads, [&](Pair& pair, i64 q, int team) {
      const i64 *a = start + 2 * q;
      return pair.evaluate(blocks + a[0], a[1] - a[0], blocks + a[1], a[2] - a[1], team);
    });
  }
  void mouths(i64 count, const i64* start, const i32* blocks, const u8* conducts, double* out, int threads) {
    each(count, 1, start, blocks, out, threads, [&](Pair& pair, i64 q, int team) {
      return pair.mouth(blocks + start[q], start[q + 1] - start[q], conducts, team);
    });
  }

  // More threads than one per 2^15 contacts do not pay: passing the updated
  // vector between processors costs more than the arithmetic it saves.
  static constexpr i64 kPerThread = i64{1} << 15;

 private:
  template <class F>
  void each(i64 count, i64 sides, const i64* start, const i32* blocks, double* out, int threads, F&& solve) {
    if (static_cast<int>(pair_.size()) < threads) pair_.resize(static_cast<std::size_t>(threads));
    std::vector<i64> work(static_cast<std::size_t>(count), 0);
    for (i64 q = 0; q < count; ++q) {
      for (i64 b = start[sides * q]; b < start[sides * (q + 1)]; ++b) work[static_cast<std::size_t>(q)] += graph_.contacts(blocks[b]);
    }
    deal(work, kPerThread, threads, [&](i64 q, int slot, int team) {
      auto& pair = pair_[static_cast<std::size_t>(slot)];
      if (!pair) pair = std::make_unique<Pair>(graph_, device_.get());
      const PairGeometry r = solve(*pair, q, team);
      const double values[4] = {r.residual, r.conductance, r.perimeter, r.mass};
      std::copy(values, values + 4, out + 4 * q);
    });
  }

  Arrangement graph_;
  std::unique_ptr<DeviceSystem> device_;
  std::vector<std::unique_ptr<Pair>> pair_;
};

}  // namespace fissure
