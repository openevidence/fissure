// Spectral sweeps: the softest direction of one group, scanned for the best
// prefix, and the two rules that decide whether that prefix pays.
#pragma once
#include "moving.hpp"
#include "spectrum.hpp"
#include "gpu.hpp"

namespace fissure {

// ----------------------------------------------------------- split rules
enum class Rule { kModularity, kInformation, kCopyRisk };

// Standard normal inverse CDF (Acklam rational approximation + one Halley step on erfc -> < 1e-15).
inline double normal_quantile(double p) {
  constexpr double a1 = -3.969683028665376e+01, a2 = 2.209460984245205e+02, a3 = -2.759285104469687e+02;
  constexpr double a4 = 1.383577518672690e+02, a5 = -3.066479806614716e+01, a6 = 2.506628277459239e+00;
  constexpr double b1 = -5.447609879822406e+01, b2 = 1.615858368580409e+02, b3 = -1.556989798598866e+02;
  constexpr double b4 = 6.680131188771972e+01, b5 = -1.328068155288572e+01;
  constexpr double c1 = -7.784894002430293e-03, c2 = -3.223964580411365e-01, c3 = -2.400758277161838e+00;
  constexpr double c4 = -2.549732539343734e+00, c5 = 4.374664141464968e+00, c6 = 2.938163982698783e+00;
  constexpr double d1 = 7.784695709041462e-03, d2 = 3.224671290700398e-01, d3 = 2.445134137142996e+00;
  constexpr double d4 = 3.754408661907416e+00;
  constexpr double p_low = 0.02425;
  const bool upper = p > 0.5;
  const double pt = upper ? 1.0 - p : p;
  double z = 0.0;
  if (pt < p_low) {
    const double q = std::sqrt(-2.0 * std::log(pt));
    z = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  } else {
    const double q = pt - 0.5, r = q * q;
    z = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q / (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
  }
  // One Halley refinement step on the lower tail Phi(z) = 0.5 * erfc(-z / sqrt(2)) for < 1e-15 symmetry.
  constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;
  constexpr double kInvSqrt2Pi = 0.39894228040143267793994605993438;
  const double err = 0.5 * std::erfc(-z * kInvSqrt2) - pt;
  const double pdf = kInvSqrt2Pi * std::exp(-0.5 * z * z);
  if (pdf > 0.0) {
    const double u = err / pdf;
    z -= u / (1.0 + 0.5 * z * u);
  }
  return upper ? -z : z;
}

// One group at a time: its softest mode, the order it implies, and the best
// prefix of that order. All in one session of one team; sums run over fixed
// blocks of rows and are added in order, so the team never shows in a result.
class Sweep {
 public:
  // Returns the length of the best prefix of `order`, zero when none pays.
  i64 run(const Csr& a, const double* degree, double total, Rule rule, int threads, std::vector<i32>& order, bool device = false) {
    a_ = a;
    n_ = a.n;
    blocks_ = (n_ + kRows - 1) / kRows;
    basis_ = static_cast<int>(std::min<i64>(n_, kBasis));
    load_.assign(1, 0);
    for (i64 b = 0; b < blocks_; ++b) load_.push_back(load_.back() + a.ptr[std::min(n_, (b + 1) * kRows)] - a.ptr[b * kRows]);
    const std::size_t n = static_cast<std::size_t>(n_);
    if (root_.size() < n) {
      for (auto* x : {&local_, &diag_, &root_, &inverse_, &bend_, &mode_}) x->resize(n);
      order_.resize(n);
      other_.resize(n);
    }
    if (static_cast<i64>(vectors_.size()) < (basis_ + 1) * n_) vectors_.reset((basis_ + 1) * n_);
    sums_[0].resize(static_cast<std::size_t>(blocks_));
    sums_[1].resize(static_cast<std::size_t>(blocks_));
    order.resize(n);
    i64 end = 0;
    if (device && n_ >= 4096 && basis_ == kBasis) {
      if (Gpu* gpu = Gpu::get()) {
        double volume = 0.0, norm = 0.0;
        bool valid = false;
        Pool::instance().team(threads, [&](int rank, int size, Barrier& barrier) {
          const auto [lo, hi] = share(load_, rank, size);
          Member me{rank, lo, hi, barrier};
          double a = 0.0, b = 0.0;
          bool ok = prepare(me, degree, total, rule, a, b);
          if (!rank) {
            valid = ok;
            volume = a;
            norm = b;
          }
        });
        if (!valid) return 0;
        bool remote = false;
        std::vector<double> other(static_cast<std::size_t>(n_));
        try {
          remote = device_mode(*gpu, norm, other.data());
        } catch (const std::bad_alloc&) {
        }
        if (remote) std::copy_n(other.data(), n_, mode_.data());
        Pool::instance().team(threads, [&](int rank, int size, Barrier& barrier) {
          const auto [lo, hi] = share(load_, rank, size);
          Member me{rank, lo, hi, barrier};
          if (!remote) iterate(me, norm);
          const i64 best = split(me, degree, total, rule, volume, order.data());
          if (!rank) end = best;
        });
        return end;
      }
    }
    Pool::instance().team(threads, [&](int rank, int size, Barrier& barrier) {
      const auto [begin, stop] = share(load_, rank, size);
      Member me{rank, begin, stop, barrier};
      double volume = 0.0, norm = 0.0;
      if (!prepare(me, degree, total, rule, volume, norm)) return;
      iterate(me, norm);
      const i64 best = split(me, degree, total, rule, volume, order.data());
      if (!rank) end = best;
    });
    return end;
  }

 private:
  static constexpr i64 kRows = 256;
  static constexpr int kBasis = 20;  // vectors kept before a restart
  struct Member {
    int rank;
    i64 begin, end;
    Barrier& barrier;
  };
  using Sums = std::array<double, kBasis + 2>;

  // Successive phases write alternate sets of partial sums, so that one can be
  // read while the next is written.
  template <class F>
  void each(const Member& me, int set, F&& f) {
    for (i64 b = me.begin; b < me.end; ++b) f(b * kRows, std::min(n_, (b + 1) * kRows), sums_[set][static_cast<std::size_t>(b)]);
    me.barrier.wait();
  }
  double total(int set, int c) const {
    double t = 0.0;
    for (const Sums& s : sums_[set]) t += s[static_cast<std::size_t>(c)];
    return t;
  }
  double* row(int j) { return vectors_.data() + static_cast<i64>(j) * n_; }

  // The operator I - D^-1/2 W D^-1/2 restricted to the group, with its constant
  // mode lifted and, for the information rule, the label information of a step
  // that stays inside taken off. The first vector is the two-step return
  // probability, which every relabelling of the vertices leaves unchanged; a
  // constant one has no direction to follow.
  bool prepare(const Member& me, const double* degree, double all, Rule rule, double& volume, double& norm) {
    if (rule == Rule::kCopyRisk && n_ < 4) return false;
    each(me, 0, [&](i64 lo, i64 hi, Sums& s) {
      s[0] = s[1] = 0.0;
      for (i64 i = lo; i < hi; ++i) {
        double inside = 0.0;
        for (i64 p = a_.ptr[i]; p < a_.ptr[i + 1]; ++p) inside += a_.w[p];
        local_[i] = inside;
        s[0] += degree[i];
        s[1] += inside;
      }
    });
    volume = total(0, 0);
    const double kept = total(0, 1), r = kept / volume, variance = r * (1.0 - r);
    double bend = 0.0;
    if (rule == Rule::kInformation && variance > 0.0) {
      // For the search only, relax binary entropy to its supremum log 2.
      const double address = 1.0 + std::log(all / volume);
      bend = std::sqrt((1.0 - r * std::log(2.0)) / (address * variance));
    }
    double* start = row(0);
    each(me, 1, [&](i64 lo, i64 hi, Sums& s) {
      for (i64 i = lo; i < hi; ++i) {
        diag_[i] = (rule == Rule::kCopyRisk) ? 1.0 : (local_[i] / degree[i]);
        root_[i] = std::sqrt(degree[i] / volume);
        inverse_[i] = 1.0 / std::sqrt(degree[i]);
        bend_[i] = root_[i] * (diag_[i] - r) * bend;
        double back = 0.0;
        for (i64 p = a_.ptr[i]; p < a_.ptr[i + 1]; ++p) back += a_.w[p] * a_.w[p] * (1.0 / degree[a_.col[p]]);
        start[i] = root_[i] * (back * (1.0 / degree[i]));
      }
      s[0] = squared_norm(start + lo, hi - lo);
      s[1] = dot(root_.data() + lo, start + lo, hi - lo);
    });
    const double raw = std::sqrt(total(1, 0)), along = total(1, 1);
    each(me, 0, [&](i64 lo, i64 hi, Sums& s) {
      for (i64 i = lo; i < hi; ++i) start[i] -= root_[i] * along;
      s[0] = squared_norm(start + lo, hi - lo);
    });
    norm = std::sqrt(total(0, 0));
    return raw != 0.0 && norm > std::sqrt(kEps) * raw;
  }

  // Thick-restart Lanczos with full reorthogonalisation for the lowest pair.
  // The small projected problem is solved by every member for itself.
  void iterate(const Member& me, double norm) {
    const int m = basis_, keep = std::max(1, m / 2);
    const double tolerance = std::sqrt(kEps);
    std::vector<double> h(static_cast<std::size_t>(m * m), 0.0), small, value, vectors;
    double *wide = mode_.data(), scale = 1.0 / norm;
    int have = 0;
    auto dots = [&](const double* w, i64 lo, i64 hi, int count, Sums& s) {
      for (int q = 0; q < count; ++q) s[static_cast<std::size_t>(q)] = dot(row(q) + lo, w + lo, hi - lo);
      s[static_cast<std::size_t>(count)] = squared_norm(w + lo, hi - lo);
    };
    auto remove = [&](double* w, i64 lo, i64 hi, int count, const Sums& c) {
      for (int q = 0; q < count; ++q) {
        const double f = c[static_cast<std::size_t>(q)];
        const double* v = row(q);
        for (i64 i = lo; i < hi; ++i) w[i] -= f * v[i];
      }
    };
    auto totals = [&](int set, int count) {
      Sums t{};
      for (const Sums& s : sums_[set]) {
        for (int c = 0; c < count; ++c) t[static_cast<std::size_t>(c)] += s[static_cast<std::size_t>(c)];
      }
      return t;
    };
    for (;;) {
      bool exhausted = false;
      int size = m;
      double beta = 0.0;
      for (int j = have; j < m; ++j) {
        double *v = row(j), *w = row(j + 1);
        each(me, 0, [&](i64 lo, i64 hi, Sums&) {
          for (i64 i = lo; i < hi; ++i) {
            v[i] *= scale;
            wide[i] = inverse_[i] * v[i];
          }
        });
        each(me, 0, [&](i64 lo, i64 hi, Sums& s) {
          for (i64 i = lo; i < hi; ++i) {
            const i64 p = a_.ptr[i];
            w[i] = diag_[i] * v[i] - inverse_[i] * gather_dot(a_.w + p, a_.col + p, wide, a_.ptr[i + 1] - p);
          }
          s[0] = dot(root_.data() + lo, v + lo, hi - lo);
          s[1] = dot(bend_.data() + lo, v + lo, hi - lo);
        });
        const double along = 2.0 * total(0, 0), off = total(0, 1);
        each(me, 1, [&](i64 lo, i64 hi, Sums& s) {
          for (i64 i = lo; i < hi; ++i) w[i] += root_[i] * along - bend_[i] * off;
          dots(w, lo, hi, j + 1, s);
        });
        const Sums first = totals(1, j + 2);
        each(me, 0, [&](i64 lo, i64 hi, Sums& s) {
          remove(w, lo, hi, j + 1, first);
          dots(w, lo, hi, j + 1, s);
        });
        const Sums second = totals(0, j + 2);
        each(me, 1, [&](i64 lo, i64 hi, Sums& s) {
          remove(w, lo, hi, j + 1, second);
          s[0] = squared_norm(w + lo, hi - lo);
        });
        beta = std::sqrt(total(1, 0));
        for (int q = 0; q <= j; ++q) {
          const std::size_t c = static_cast<std::size_t>(q);
          h[static_cast<std::size_t>(q * m + j)] = h[static_cast<std::size_t>(j * m + q)] = first[c] + second[c];
        }
        // A remainder that still shrinks at the second correction is rounding
        // noise: the reachable subspace is complete and its projection exact.
        if (!(beta > 0.717 * std::sqrt(second[static_cast<std::size_t>(j + 1)])) || j + 1 >= n_) {
          exhausted = true;
          size = j + 1;
          break;
        }
        scale = 1.0 / beta;
        if (j + 1 < m) h[static_cast<std::size_t>((j + 1) * m + j)] = h[static_cast<std::size_t>(j * m + j + 1)] = beta;
      }
      small.resize(static_cast<std::size_t>(size * size));
      for (int i = 0; i < size; ++i) std::copy_n(h.data() + i * m, size, small.data() + i * size);
      value.resize(static_cast<std::size_t>(size));
      vectors.resize(static_cast<std::size_t>(size * size));
      symmetric_eigen(small.data(), size, value.data(), vectors.data(), 1);
      const double residual = exhausted ? 0.0 : std::fabs(beta * vectors[static_cast<std::size_t>(size - 1)]);
      const bool done = exhausted || residual <= tolerance * std::max(std::pow(kEps, 2.0 / 3.0), std::fabs(value[0]));
      const int kept = done ? 1 : keep;
      each(me, 0, [&](i64 lo, i64 hi, Sums&) {
        double mixed[kBasis / 2 + 1][kRows];
        for (int k = 0; k < kept; ++k) {
          std::fill(mixed[k], mixed[k] + (hi - lo), 0.0);
          for (int j = 0; j < size; ++j) {
            const double c = vectors[static_cast<std::size_t>(k * size + j)];
            const double* v = row(j) + lo;
            for (i64 i = 0; i < hi - lo; ++i) mixed[k][i] += c * v[i];
          }
        }
        if (done) {
          for (i64 i = lo; i < hi; ++i) mode_[i] = mixed[0][i - lo] * inverse_[i];
          return;
        }
        for (int k = 0; k < kept; ++k) std::copy_n(mixed[k], hi - lo, row(k) + lo);
        std::copy_n(row(m) + lo, hi - lo, row(kept) + lo);
      });
      if (done) {
        if (!me.rank) eigenvalue_ = value[0];
        return;
      }
      std::fill(h.begin(), h.end(), 0.0);
      for (int k = 0; k < kept; ++k) {
        h[static_cast<std::size_t>(k * m + k)] = value[static_cast<std::size_t>(k)];
        h[static_cast<std::size_t>(k * m + kept)] = h[static_cast<std::size_t>(kept * m + k)] = beta * vectors[static_cast<std::size_t>(k * size + size - 1)];
      }
      have = kept;
    }
  }

  // Scan all prefixes. The change of the cut at each vertex depends only on
  // the ranks of its neighbours.
  i64 split(const Member& me, const double* degree, double all, Rule rule, double volume, i32* order) {
    if (!me.rank) {
      if (rule == Rule::kCopyRisk) {
        double skew = 0.0;
        for (i64 i = 0; i < n_; ++i) skew += degree[i] * mode_[i] * mode_[i] * mode_[i];
        if (skew < 0.0) {
          for (i64 i = 0; i < n_; ++i) mode_[i] = -mode_[i];
        }
      }
      std::pair<u64, i32>*from = order_.data(), *to = other_.data();
      sort_values(mode_.data(), n_, from, to);
      if (from != order_.data()) order_.swap(other_);
    }
    me.barrier.wait();
    double *rank = bend_.data(), *change = diag_.data();
    each(me, 0, [&](i64 lo, i64 hi, Sums&) {
      for (i64 t = lo; t < hi; ++t) {
        order[t] = order_[static_cast<std::size_t>(t)].second;
        rank[order[t]] = static_cast<double>(t);
      }
    });
    each(me, 0, [&](i64 lo, i64 hi, Sums&) {
      for (i64 i = lo; i < hi; ++i) {
        double after = 0.0, before = 0.0;
        for (i64 p = a_.ptr[i]; p < a_.ptr[i + 1]; ++p) {
          const i64 j = a_.col[p];
          if (rank[j] > rank[i]) after += a_.w[p];
          if (rank[j] < rank[i]) before += a_.w[p];
        }
        change[i] = after - before;
      }
    });
    if (me.rank) return 0;
    if (rule == Rule::kCopyRisk) return by_copy_risk(degree, volume, order);
    return rule == Rule::kInformation ? by_information(degree, all, volume, order) : by_modularity(degree, all, volume, order);
  }

  // One-step stability against the global volume.
  i64 by_modularity(const double* degree, double all, double volume, const i32* order) const {
    double left = 0.0, right = volume, cut = 0.0, best = 0.0;
    i64 end = 0;
    for (i64 t = 0; t + 1 < n_; ++t) {
      const i32 i = order[t];
      left += degree[i];
      right -= degree[i];
      cut += diag_[i];
      const double gain = left * right - all * cut;
      if (gain > best) {
        best = gain;
        end = t + 1;
      }
    }
    return end;
  }

  // Conditional information per visit: p, q are the children's shares of the
  // parent volume. Part of the label variance p q is predicted by whether a
  // step stays inside; the rest earns the address it reveals on a retained
  // step, and each crossing forfeits the parent's address.
  i64 by_information(const double* degree, double all, double volume, const i32* order) const {
    double kept = 0.0;
    for (i64 i = 0; i < n_; ++i) kept += local_[i];
    const double retained = kept / volume, variability = retained * (1.0 - retained), address = 1.0 + std::log(all / volume);
    double left = 0.0, right = volume, cut = 0.0, difference = 0.0, best = 0.0;
    i64 end = 0;
    for (i64 t = 0; t + 1 < n_; ++t) {
      const i32 i = order[t];
      left += degree[i];
      right -= degree[i];
      difference += local_[i] - retained * degree[i];
      cut += diag_[i];
      if (right <= 0.0) continue;  // below floating-point resolution
      const double p = left / volume, q = right / volume;
      const double info = -p * std::log(p) - q * std::log(q);
      const double slope = difference / volume;
      const double predicted = variability > 0.0 ? slope * slope / variability : 0.0;
      const double gain = predicted + (p * q - predicted) * (retained * info) - address * cut / volume;
      if (gain > best) {
        best = gain;
        end = t + 1;
      }
    }
    return end;
  }

  // Exact stationary neighbor-copy squared-error risk gain over the continuous
  // bivariate Gaussian-copula forecast at the mode's own lag-1 correlation rho = 1 - lambda_0.
  i64 by_copy_risk(const double* degree, double volume, const i32* order) const {
    const double rho = 1.0 - eigenvalue_;
    if (!(0.5 < rho && rho < 1.0 + 1e-9) || n_ < 4) return 0;
    const double rho_c = std::min(rho, 1.0 - 1e-12);
    const double alpha = std::asin(rho_c);
    // 12-point Gauss-Legendre quadrature on [0, 1] for Plackett/Sheppard copula integral (< 1e-14 error).
    static constexpr double kT[12] = {
        0.009219682876640374, 0.047941371814762570, 0.115048662902847644, 0.206341022856691287,
        0.316084250500909887, 0.437383295744265549, 0.562616704255734451, 0.683915749499090113,
        0.793658977143308713, 0.884951337097152356, 0.952058628185237430, 0.990780317123359626};
    static constexpr double kW[12] = {
        0.023587668193255914, 0.053469662997659215, 0.080039164271673114, 0.101583713361532961,
        0.116746268269177401, 0.124573522906701395, 0.124573522906701395, 0.116746268269177401,
        0.101583713361532961, 0.080039164271673114, 0.053469662997659215, 0.023587668193255914};
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    double inv_1pu[12], wt[12];
    for (int q = 0; q < 12; ++q) {
      inv_1pu[q] = 1.0 / (1.0 + std::sin(alpha * kT[q]));
      wt[q] = (alpha * kInvTwoPi) * kW[q];
    }
    double total_local = 0.0;
    for (i64 i = 0; i < n_; ++i) total_local += local_[i];
    double left = 0.0, right = volume, left_l = 0.0, cut = 0.0, best = 0.0;
    i64 end = 0;
    for (i64 t = 0; t + 1 < n_; ++t) {
      const i32 i = order[t];
      left += degree[i];
      right -= degree[i];
      left_l += local_[i];
      cut += diag_[i];
      if (t < 1 || t > n_ - 3 || left <= 0.0 || right <= 0.0) continue;
      const double p = left / volume, q = right / volume;
      const double pq = p * q;
      const double right_l = total_local - left_l;
      const double r_emp = q * (left_l / left) + p * (right_l / right) - cut / (volume * pq);
      if (!(r_emp > 0.5)) continue;
      const double pc = std::min(1.0 - 1e-12, std::max(1e-12, p));
      const double z = normal_quantile(pc);
      const double z2 = z * z;
      double cov = 0.0;
      for (int qi = 0; qi < 12; ++qi) cov += wt[qi] * std::exp(-z2 * inv_1pu[qi]);
      const double r_cop = cov / (pc * (1.0 - pc));
      if (r_emp > r_cop) {
        const double gain = pq * (r_emp - r_cop);
        if (gain > best) {
          best = gain;
          end = t + 1;
        }
      }
    }
    return end;
  }

  bool device_mode(Gpu& gpu, double norm, double* result) {
    using Address = detail::Driver::Address;
    struct Task {
      int n, stride, blocks, basis;
      Address ptr, col, w, diag, root, bend, inverse, v, wide, a, b, st, h, mix;
    } x{};
    const int m = basis_, keep = m / 2;
    const i64 n = n_, edges = a_.ptr[n_], rows = (n + 31) / 32 * 32;
    const i64 length = 4 + 2 * m * m + n + 1 + (edges + 3) / 4 + edges + (m + 6) * rows + 2 * (m + 2) * blocks_;
    detail::Queue stream(gpu);
    if (length > memory_) {
      area_ = detail::Remote(gpu, 8 * length, true);
      memory_ = length;
    }
    auto* host = area_.as<double>();
    x.n = n;
    x.stride = rows;
    x.blocks = blocks_;
    x.basis = m;
    i64 filled = 0;
    auto slot = [&](Address& ptr, i64 size) {
      auto* ret = host + filled;
      ptr = area_.at + filled * 8;
      filled += size;
      return ret;
    };
    double *state = slot(x.st, 4), *h = slot(x.h, m * m), *mix = slot(x.mix, m * m);
    std::memcpy(slot(x.ptr, n + 1), a_.ptr, 8 * (n + 1));
    std::memcpy(slot(x.col, (edges + 3) / 4), a_.col, 2 * edges);
    std::memcpy(slot(x.w, edges), a_.w, 8 * edges);
    for (auto p : {std::pair{&x.diag, diag_.data()}, {&x.root, root_.data()}, {&x.bend, bend_.data()}, {&x.inverse, inverse_.data()}})
      std::copy_n(p.second, n, slot(*p.first, rows));
    std::copy_n(row(0), n, slot(x.v, rows));
    std::fill_n(state, 4 + 2 * m * m, 0.0);
    state[1] = 1.0 / norm;
    Gpu::check(gpu.upload(area_.at, host, 8 * filled, stream));
    filled += m * rows;
    slot(x.wide, rows);
    slot(x.a, (m + 2) * blocks_);
    slot(x.b, (m + 2) * blocks_);
    if (filled != length) throw std::logic_error("Unexpected spectral layout.");
    int have = 0;
    std::vector<double> small(static_cast<std::size_t>(m * m)), value(static_cast<std::size_t>(m));
    for (;;) {
      for (int j = have; j < m; ++j) {
        void* args[] = {&x, &j};
        gpu.run(Gpu::kModeScale, stream, x.blocks, 1, 0, args);
        gpu.run(Gpu::kModeTimes, stream, (x.n + 31) / 32, 1, 0, args);
        gpu.run(Gpu::kModeOff, stream, x.blocks, 1, 0, args);
        gpu.run(Gpu::kModeFirst, stream, x.blocks, 1, 0, args);
        gpu.run(Gpu::kModeLast, stream, x.blocks, 1, 0, args);
        gpu.run(Gpu::kModeTest, stream, 1, 1, 0, args);
      }
      Gpu::check(gpu.download(state, x.st, 8 * (4 + m * m), stream));
      Gpu::check(gpu.wait(stream));
      const bool exhausted = state[0] != 0.0;
      int size = exhausted ? static_cast<int>(state[0]) : m;
      for (int k = 0; k < size; ++k) std::copy_n(h + k * m, size, small.data() + k * size);
      symmetric_eigen(small.data(), size, value.data(), mix, 1);
      const double beta = state[2];
      const double residual = exhausted ? 0.0 : std::fabs(beta * mix[size - 1]);
      const bool done = exhausted || residual <= std::sqrt(kEps) * std::max(std::pow(kEps, 2.0 / 3.0), std::fabs(value[0]));
      int kept = done ? 1 : keep;
      std::fill_n(h, m * m, 0.0);
      if (!done)
        for (int k = 0; k < keep; ++k) {
          h[k * m + k] = value[k];
          h[k * m + kept] = h[kept * m + k] = beta * mix[k * size + size - 1];
        }
      Gpu::check(gpu.upload(x.h, h, 8 * (m * m + kept * size), stream));
      void* args[] = {&x, &size, &kept};
      gpu.run(Gpu::kModeMix, stream, x.blocks, 1, 0, args);
      if (done) {
        eigenvalue_ = value[0];
        break;
      }
      have = keep;
    }
    Gpu::check(gpu.download(host, x.wide, 8 * n, stream));
    Gpu::check(gpu.wait(stream));
    std::copy_n(host, n, result);
    return true;
  }
  detail::Remote area_;
  i64 memory_ = 0;

  Csr a_;
  i64 n_ = 0, blocks_ = 0;
  int basis_ = 0;
  double eigenvalue_ = 0.0;
  std::vector<i64> load_;
  std::vector<Sums> sums_[2];
  std::vector<double> local_, diag_, root_, inverse_, bend_, mode_;
  std::vector<std::pair<u64, i32>> order_, other_;
  Buffer<double> vectors_;
};

}  // namespace fissure
