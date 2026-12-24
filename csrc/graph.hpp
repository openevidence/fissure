// Pilot support, resolution caps and the reversible contact measure.
#pragma once
#include "dense.hpp"
#include "moving.hpp"
#include "nearest.hpp"

namespace fissure {

// ------------------------------------------------------- biconnected pilots
struct Mesh {  // symmetric adjacency, sorted rows, no self contacts
  Buffer<i64> ptr;
  Buffer<u16> col;
};

// Union of directed lists idx[i, :len[i]] with their reversals.
inline void unite(const u16* idx, i64 n, i64 stride, const i64* len, int threads, Mesh& mesh) {
  Buffer<i64> in(n + 1);
  for (i64 i = 0; i < n; ++i) {
    for (i64 t = 0; t < len[i]; ++t) ++in[idx[i * stride + t] + 1];
  }
  for (i64 i = 0; i < n; ++i) in[i + 1] += in[i];
  Buffer<u16> from(in[n]);
  {
    Buffer<i64> at(n);
    for (i64 i = 0; i < n; ++i) at[i] = in[i];
    for (i64 i = 0; i < n; ++i) {
      for (i64 t = 0; t < len[i]; ++t) from[at[idx[i * stride + t]]++] = static_cast<u16>(i);
    }
  }
  Buffer<i64> start(n + 1);
  for (i64 i = 0; i < n; ++i) start[i + 1] = start[i] + len[i] + in[i + 1] - in[i];
  Buffer<u16> wide(start[n]);
  mesh.ptr.reset(n + 1);
  parallel_for(n, 1024, threads, [&](i64 a, i64 b, int) {
    std::vector<u16> own;
    for (i64 i = a; i < b; ++i) {
      own.assign(idx + i * stride, idx + i * stride + len[i]);
      std::sort(own.begin(), own.end());
      u16* end = std::set_union(own.begin(), own.end(), from.data() + in[i], from.data() + in[i + 1], wide.data() + start[i]);
      mesh.ptr[i + 1] = end - (wide.data() + start[i]);
    }
  });
  for (i64 i = 0; i < n; ++i) mesh.ptr[i + 1] += mesh.ptr[i];
  mesh.col.reset(mesh.ptr[n]);
  parallel_for(n, 4096, threads, [&](i64 a, i64 b, int) {
    for (i64 i = a; i < b; ++i) std::copy_n(wide.data() + start[i], mesh.ptr[i + 1] - mesh.ptr[i], mesh.col.data() + mesh.ptr[i]);
  });
}

// Size of the largest vertex-biconnected block at each vertex, and a state id
// shared by vertices whose set of largest blocks is the same.
inline void populations(const Mesh& mesh, i64 n, i64* population, i64* state) {
  const i64 m = mesh.col.size() / 2;
  Buffer<i64> next(n), left(m), right(m);
  Buffer<i32> discovery(n), low(n), parent(n), seen(n);
  discovery.fill(-1);
  parent.fill(-1);
  seen.fill(-1);
  std::vector<i32> nodes;
  std::vector<i64> start{0};
  nodes.reserve(static_cast<std::size_t>(2 * n));
  for (i64 i = 0; i < n; ++i) next[i] = mesh.ptr[i];
  i64 top = 0;
  i32 step = 0, block = 0;
  for (i64 root = 0; root < n; ++root) {
    if (discovery[root] >= 0) continue;
    i64 i = root;
    discovery[i] = low[i] = step++;
    while (i >= 0) {
      if (next[i] < mesh.ptr[i + 1]) {
        const i64 j = mesh.col[next[i]++];
        if (j == parent[i] || discovery[j] >= discovery[i]) continue;
        left[top] = i;
        right[top++] = j;
        if (discovery[j] < 0) {
          parent[j] = static_cast<i32>(i);
          i = j;
          discovery[i] = low[i] = step++;
        } else {
          low[i] = std::min(low[i], discovery[j]);
        }
        continue;
      }
      const i64 a = parent[i];
      if (a >= 0) {
        low[a] = std::min(low[a], low[i]);
        if (low[i] >= discovery[a]) {
          while (top) {
            --top;
            const i64 u = left[top], v = right[top];
            for (i64 x : {u, v}) {
              if (seen[x] != block) {
                seen[x] = block;
                nodes.push_back(static_cast<i32>(x));
              }
            }
            if (u == a && v == i) break;
          }
          ++block;
          start.push_back(static_cast<i64>(nodes.size()));
        }
      }
      i = a;
    }
  }
  std::fill(population, population + n, i64{0});
  for (i32 b = 0; b < block; ++b) {
    const i64 size = start[b + 1] - start[b];
    for (i64 p = start[b]; p < start[b + 1]; ++p) population[nodes[p]] = std::max(population[nodes[p]], size);
  }
  // Two blocks share at most one vertex, so a vertex with several largest
  // blocks is alone in its state.
  Buffer<i64> label(n), ties(n);
  for (i32 b = 0; b < block; ++b) {
    const i64 size = start[b + 1] - start[b];
    for (i64 p = start[b]; p < start[b + 1]; ++p) {
      if (population[nodes[p]] == size) {
        label[nodes[p]] = b;
        ++ties[nodes[p]];
      }
    }
  }
  i64 extra = block;
  for (i64 i = 0; i < n; ++i) {
    if (ties[i] > 1) label[i] = extra++;
  }
  Buffer<i64> rank(extra + 1);
  for (i64 i = 0; i < n; ++i) rank[label[i]] = 1;
  i64 id = 0;
  for (i64 b = 0; b <= extra; ++b) {
    if (rank[b]) rank[b] = id++;
  }
  for (i64 i = 0; i < n; ++i) state[i] = rank[label[i]];
}

inline double spacing(double x) {
  const double ax = std::fabs(x);
  return std::nextafter(ax, std::numeric_limits<double>::infinity()) - ax;
}

inline double wilkinson_slack(i64 d, double norm_x, double dk) {
  const double root = std::sqrt(std::max(dk, 0.0));
  return static_cast<double>(d + 4) * kEps * (2.0 * root * (2.0 * norm_x + root) + dk);
}

inline i64 pilot_length(i64 count) {
  return std::min<i64>(count - 1, static_cast<i64>(std::ceil(2.0 * std::log(static_cast<double>(count)))));
}

// Symmetric pilot union using closed tie-shells for rows with cutoff ties,
// returning true if at least two vertices are universal (2-vertex-connected).
inline bool unite_shells(const Source& sites, const double* spread, const u16* idx, i64 n, i64 stride, const i64* pilot,
                         const std::vector<u32>& tied_rows, const std::vector<u8>& is_tied, const double* hi_bound, int threads, Mesh& mesh) {
  const i64 nt = static_cast<i64>(tied_rows.size());
  std::atomic<i64> universal{0};
  for (i64 i = 0; i < n; ++i) {
    if (!is_tied[static_cast<std::size_t>(i)] && pilot[i] >= n - 1) universal.fetch_add(1, std::memory_order_relaxed);
  }
  std::vector<std::vector<u16>> tied_adj(static_cast<std::size_t>(n));
  std::vector<u32> place;
  std::vector<double> q_reach, q_spread;
  // Probe a small leading batch first so universal-shell graphs exit immediately
  // without scanning the full table, then scan remaining tied rows in one pass.
  for (i64 c0 = 0, step = std::min<i64>(nt, 64); c0 < nt; c0 += step, step = nt - c0) {
    if (n >= 2 && universal.load(std::memory_order_relaxed) >= 2) return true;
    const i64 c1 = std::min(nt, c0 + step);
    const i64 len = c1 - c0;
    const u32* q_excl = tied_rows.data() + c0;
    const Source q_src = select(sites, len, [&](i64 t) { return static_cast<i64>(q_excl[t]); }, place);
    q_reach.resize(static_cast<std::size_t>(len));
    for (i64 t = 0; t < len; ++t) q_reach[static_cast<std::size_t>(t)] = hi_bound[q_excl[t]];
    Ranking want;
    want.ref_spread = spread;
    if (spread) {
      q_spread.resize(static_cast<std::size_t>(len));
      for (i64 t = 0; t < len; ++t) q_spread[static_cast<std::size_t>(t)] = spread[q_excl[t]];
      want.query_spread = q_spread.data();
    }
    Within(sites, q_src, want, q_reach.data(), q_excl, threads).run(
        [&](i64 r, const std::vector<u32>& id, const std::vector<double>& d2) {
          const i64 orig = static_cast<i64>(q_excl[r]);
          const double hi = q_reach[static_cast<std::size_t>(r)];
          auto& adj = tied_adj[static_cast<std::size_t>(orig)];
          adj.reserve(id.size());
          for (std::size_t t = 0; t < id.size(); ++t) {
            if (d2[t] <= hi) adj.push_back(static_cast<u16>(id[t]));
          }
          if (static_cast<i64>(adj.size()) >= n - 1) universal.fetch_add(1, std::memory_order_relaxed);
        });
  }
  if (n >= 2 && universal.load(std::memory_order_relaxed) >= 2) return true;

  Buffer<i64> in(n + 1);
  for (i64 i = 0; i < n; ++i) {
    if (is_tied[static_cast<std::size_t>(i)]) {
      for (u16 j : tied_adj[static_cast<std::size_t>(i)]) ++in[j + 1];
    } else {
      for (i64 t = 0; t < pilot[i]; ++t) ++in[idx[i * stride + t] + 1];
    }
  }
  for (i64 i = 0; i < n; ++i) in[i + 1] += in[i];
  Buffer<u16> from(in[n]);
  {
    Buffer<i64> at(n);
    for (i64 i = 0; i < n; ++i) at[i] = in[i];
    for (i64 i = 0; i < n; ++i) {
      if (is_tied[static_cast<std::size_t>(i)]) {
        for (u16 j : tied_adj[static_cast<std::size_t>(i)]) from[at[j]++] = static_cast<u16>(i);
      } else {
        for (i64 t = 0; t < pilot[i]; ++t) from[at[idx[i * stride + t]]++] = static_cast<u16>(i);
      }
    }
  }
  Buffer<i64> start(n + 1);
  for (i64 i = 0; i < n; ++i) {
    const i64 own_len = is_tied[static_cast<std::size_t>(i)] ? static_cast<i64>(tied_adj[static_cast<std::size_t>(i)].size()) : pilot[i];
    start[i + 1] = start[i] + own_len + in[i + 1] - in[i];
  }
  Buffer<u16> wide(start[n]);
  mesh.ptr.reset(n + 1);
  parallel_for(n, 1024, threads, [&](i64 a, i64 b, int) {
    std::vector<u16> own;
    for (i64 i = a; i < b; ++i) {
      u16* end = nullptr;
      if (is_tied[static_cast<std::size_t>(i)]) {
        const auto& adj = tied_adj[static_cast<std::size_t>(i)];
        end = std::set_union(adj.begin(), adj.end(), from.data() + in[i], from.data() + in[i + 1], wide.data() + start[i]);
      } else {
        own.assign(idx + i * stride, idx + i * stride + pilot[i]);
        std::sort(own.begin(), own.end());
        end = std::set_union(own.begin(), own.end(), from.data() + in[i], from.data() + in[i + 1], wide.data() + start[i]);
      }
      mesh.ptr[i + 1] = end - (wide.data() + start[i]);
    }
  });
  for (i64 i = 0; i < n; ++i) mesh.ptr[i + 1] += mesh.ptr[i];
  mesh.col.reset(mesh.ptr[n]);
  parallel_for(n, 4096, threads, [&](i64 a, i64 b, int) {
    for (i64 i = a; i < b; ++i) std::copy_n(wide.data() + start[i], mesh.ptr[i + 1] - mesh.ptr[i], mesh.col.data() + mesh.ptr[i]);
  });
  return false;
}

// Greatest fixed point of the population map, then the balanced contact width.
inline void balance(const Source& sites, const double* spread, const u16* idx, const double* dist, i64 n, i64 stride, i64 dist_stride,
                    double dimension, double* width, i64* population, double* inverse, i64* state, int threads) {
  const i64 d = sites.d;
  Buffer<double> norm_x(n);
  parallel_for(n, 1024, threads, [&](i64 a, i64 b, int) {
    std::vector<double> x(static_cast<std::size_t>(d));
    for (i64 i = a; i < b; ++i) {
      load_normalized(sites, i, x.data());
      norm_x[i] = std::sqrt(squared_norm(x.data(), d));
    }
  });
  Buffer<i64> pilot(n);
  pilot.fill(pilot_length(n));
  Buffer<double> hi_bound(n);
  std::vector<u8> is_tied(static_cast<std::size_t>(n));
  std::vector<u32> tied_rows;
  for (;;) {
    tied_rows.clear();
    std::fill(is_tied.begin(), is_tied.end(), u8{0});
    for (i64 i = 0; i < n; ++i) {
      const i64 p = pilot[i];
      if (p < dist_stride) {
        const double* r = dist + i * dist_stride;
        const double dk = r[p - 1] * r[p - 1];
        const double hi = dk + wilkinson_slack(d, norm_x[i], dk);
        if (r[p] * r[p] <= hi + 2.0 * spacing(hi)) {
          hi_bound[i] = hi;
          is_tied[static_cast<std::size_t>(i)] = 1;
          tied_rows.push_back(static_cast<u32>(i));
        }
      }
    }
    if (tied_rows.empty()) {
      Mesh mesh;
      unite(idx, n, stride, pilot.data(), threads, mesh);
      populations(mesh, n, population, state);
    } else {
      Mesh mesh;
      if (unite_shells(sites, spread, idx, n, stride, pilot.data(), tied_rows, is_tied, hi_bound.data(), threads, mesh)) {
        std::fill(population, population + n, n);
        std::fill(state, state + n, i64{0});
      } else {
        populations(mesh, n, population, state);
      }
    }
    bool same = true;
    for (i64 i = 0; i < n; ++i) {
      const i64 p = pilot_length(population[i]);
      same = same && p == pilot[i];
      pilot[i] = p;
    }
    if (same) break;
  }
  const double ambient = 1.0 / dimension;
  Buffer<double> dilation(n);
  parallel_for(n, 2048, threads, [&](i64 a, i64 b, int) {
    for (i64 i = a; i < b; ++i) {
      const i64 p = pilot[i];
      if (p <= 1) {
        dilation[i] = ambient;
        continue;
      }
      const double* r = dist + i * dist_stride;
      const double outer = r[p - 1];
      const double dk = outer * outer;
      const double slack = wilkinson_slack(d, norm_x[i], dk);
      double sum = 0.0;
      if (outer > 0.0) {
        for (i64 t = 0; t + 1 < p; ++t) {
          if (dk - r[t] * r[t] > slack) sum += std::log(outer / r[t]);
        }
      }
      dilation[i] = sum / static_cast<double>(p - 1);
    }
  });
  i64 states = 0;
  for (i64 i = 0; i < n; ++i) states = std::max(states, state[i] + 1);
  Buffer<double> total(states), members(states);
  for (i64 i = 0; i < n; ++i) {
    total[state[i]] += dilation[i];
    members[state[i]] += 1.0;
  }
  for (i64 i = 0; i < n; ++i) {
    const double mean = total[state[i]] / members[state[i]];
    const double local = std::min(1.0, std::max(ambient, mean));
    const double count = static_cast<double>(population[i]);
    const double observed = static_cast<double>(pilot[i]) / (count - 1.0);
    inverse[i] = observed * ambient + (1.0 - observed) * local;
    const double mass = 2.0 * std::log(count);
    const double k = mass * std::pow(count / mass, inverse[i] / (1.0 + inverse[i]));
    width[i] = std::min(count - 1.0, k);
  }
}

// ------------------------------------------------------------- resolution
// log Gamma for positive arguments (Cephes, as in SciPy), kept so that both
// builds of the caps agree to the last bits of the difference taken below.
inline double log_gamma(double x) {
  static const double A[] = {8.11614167470508450300E-4, -5.95061904284301438324E-4, 7.93650340457716943945E-4,
                             -2.77777777730099687205E-3, 8.33333333333331927722E-2};
  static const double B[] = {-1.37825152569120859100E3, -3.88016315134637840924E4, -3.31612992738871184744E5,
                             -1.16237097492762307383E6, -1.72173700820839662146E6, -8.53555664245765465627E5};
  static const double C[] = {-3.51815701436523470549E2, -1.70642106651881159223E4, -2.20528590553854454839E5,
                             -1.13933444367982507207E6, -2.53252307177582951285E6, -2.01889141433532773231E6};
  auto poly = [](double t, const double* c, int terms, double lead) {
    double v = lead;
    for (int i = 0; i < terms; ++i) v = v * t + c[i];
    return v;
  };
  if (x < 13.0) {
    double z = 1.0, p = 0.0, u = x;
    while (u >= 3.0) {
      p -= 1.0;
      u = x + p;
      z *= u;
    }
    while (u < 2.0) {
      z /= u;
      p += 1.0;
      u = x + p;
    }
    z = std::fabs(z);
    if (u == 2.0) return std::log(z);
    p -= 2.0;
    x += p;
    return std::log(z) + x * poly(x, B + 1, 5, B[0]) / poly(x, C, 6, 1.0);
  }
  double q = (x - 0.5) * std::log(x) - x + 0.91893853320467274178;
  if (x > 1.0e8) return q;
  const double p = 1.0 / (x * x);
  if (x >= 1000.0) return q + ((7.9365079365079365079365e-4 * p - 2.7777777777777777777778e-3) * p + 0.0833333333333333333333) / x;
  return q + poly(p, A + 1, 4, A[0]) / x;
}

struct Support {  // everything the pilot stage knows about each site
  const i64* count;
  const double* width;
  const i64* population;
  const double* inverse;
  const i64* state;
};

// First-shell neighbours of each site: one nearest site, or all sites tied
// with it to within rounding.
struct Shell {
  const i64* ptr;
  const u16* col;
};

// RMS error of one step measured against a midpoint within its state. With
// delta the step to a nearest site, the change of squared radius and twice the
// projection of the midpoint (covariance: half the empirical one) on delta are
// independent. The extrapolation concerns only the unobserved part.
//
// The cap of a state needs only a weighted sum of forms delta' C delta. Over
// the sites with one nearest neighbour that is <C, D>, D = sum w delta delta'.
inline void resolution(const Source& sites, const Support& s, const Shell& shell, const double* radius2, double* caps, int threads) {
  const i64 n = sites.n, d = sites.d;
  i64 states = 0;
  for (i64 i = 0; i < n; ++i) states = std::max(states, s.state[i] + 1);
  std::vector<i32> label(static_cast<std::size_t>(n));
  for (i64 i = 0; i < n; ++i) label[static_cast<std::size_t>(i)] = static_cast<i32>(s.state[i]);
  const Members members(label.data(), n, static_cast<i32>(states));
  auto solve = [&](i32 c) {
    const i32* item = members.begin(c);
    const i64 size = members.size(c);
    std::vector<double> center(static_cast<std::size_t>(d), 0.0), p(static_cast<std::size_t>(size)), w(static_cast<std::size_t>(size));
    double total = 0.0;
    for (i64 t = 0; t < size; ++t) total += static_cast<double>(s.count[item[t]]);
    {
      std::vector<double> row(static_cast<std::size_t>(d));
      for (i64 t = 0; t < size; ++t) {
        p[static_cast<std::size_t>(t)] = static_cast<double>(s.count[item[t]]) / total;
        load_normalized(sites, item[t], row.data());
        for (i64 h = 0; h < d; ++h) center[static_cast<std::size_t>(h)] += p[static_cast<std::size_t>(t)] * row[static_cast<std::size_t>(h)];
      }
    }
    auto load = [&](i64 i, double* out) {
      load_normalized(sites, i, out);
      for (i64 h = 0; h < d; ++h) out[h] -= center[static_cast<std::size_t>(h)];
    };
    double direct = 0.0;
    std::vector<i64> plain, tied;
    for (i64 t = 0; t < size; ++t) {
      const i32 i = item[t];
      const double eta = 2.0 * s.inverse[i], m = static_cast<double>(s.population[i]);
      const double gain = std::exp(log_gamma(m + eta) - log_gamma(m) - log_gamma(1.0 + eta));
      const double share = s.width[i] / (m - 1.0);
      w[static_cast<std::size_t>(t)] = p[static_cast<std::size_t>(t)] * ((1.0 - share) * gain);
      direct += p[static_cast<std::size_t>(t)] * share * (radius2[i] * radius2[i]);
      (shell.ptr[i + 1] - shell.ptr[i] == 1 ? plain : tied).push_back(t);
    }
    // C = sum p z z' over the centred rows of this state; formed only when it
    // is smaller than the rows it summarises.
    const bool small = size < d;
    Buffer<double> covariance(small ? size * d : d * d);
    auto weighted = [&](i64 a, i64 b, double* out) {
      for (i64 t = a; t < b; ++t, out += d) {
        const double root = std::sqrt(p[static_cast<std::size_t>(t)]);
        load(item[t], out);
        for (i64 h = 0; h < d; ++h) out[h] *= root;
      }
    };
    if (small) weighted(0, size, covariance.data());
    else add_scatter(size, d, weighted, covariance.data(), threads);

    double beyond = 0.0;
    if (!plain.empty()) {
      const i64 count = static_cast<i64>(plain.size());
      std::vector<double> change(plain.size());
      auto steps = [&](i64 a, i64 b, double* out) {
        std::vector<double> y(static_cast<std::size_t>(d));
        for (i64 e = a; e < b; ++e, out += d) {
          const i64 t = plain[static_cast<std::size_t>(e)];
          load(item[t], out);
          load(shell.col[shell.ptr[item[t]]], y.data());
          const double root = std::sqrt(w[static_cast<std::size_t>(t)]);
          double move = 0.0;
          for (i64 h = 0; h < d; ++h) {
            const double step = out[h] - y[static_cast<std::size_t>(h)];
            move += (out[h] + y[static_cast<std::size_t>(h)]) * step;
            out[h] = root * step;
          }
          change[static_cast<std::size_t>(e)] = w[static_cast<std::size_t>(t)] * move * move;
        }
      };
      double form;
      if (small) {
        const RowFactor right(size, d, [&](i64 a, i64 b, double* out) { std::copy(covariance.data() + a * d, covariance.data() + b * d, out); }, threads);
        form = parallel_sum(count, 64, threads_for(count * size * d, i64{1} << 18, threads), [&](i64 a, i64 b) {
          Buffer<double> z((b - a) * d), y((b - a) * size);
          steps(a, b, z.data());
          right.multiply(z.data(), b - a, y.data(), size);
          return squared_norm(y.data(), (b - a) * size);
        });
      } else {
        Buffer<double> spread(d * d);
        add_scatter(count, d, steps, spread.data(), threads, 2 * d);
        form = parallel_sum(d * d, i64{1} << 15, threads, [&](i64 a, i64 b) { return dot(covariance.data() + a, spread.data() + a, b - a); });
      }
      for (double v : change) beyond += v;
      beyond += 2.0 * form;
    }
    if (!tied.empty()) {
      auto image = [&](const double* x, double* out) {  // out = C x
        std::fill(out, out + d, 0.0);
        for (i64 u = 0; u < (small ? size : d); ++u) {
          const double* z = covariance.data() + u * d;
          const double along = small ? dot(z, x, d) : x[u];
          for (i64 h = 0; h < d; ++h) out[h] += along * z[h];
        }
      };
      // Squared radius and form of every site met in a tied shell.
      std::vector<i32> met;
      for (i64 t : tied) {
        met.insert(met.end(), shell.col + shell.ptr[item[t]], shell.col + shell.ptr[item[t] + 1]);
        if (static_cast<i64>(met.size()) > 4 * n) {
          std::sort(met.begin(), met.end());
          met.erase(std::unique(met.begin(), met.end()), met.end());
        }
      }
      std::sort(met.begin(), met.end());
      met.erase(std::unique(met.begin(), met.end()), met.end());
      std::vector<double> square(met.size()), form(met.size());
      const i64 grain = std::max<i64>(1, 65536 / (d * (small ? size : d) + 1));
      parallel_for(static_cast<i64>(met.size()), grain, threads, [&](i64 a, i64 b, int) {
        std::vector<double> y(static_cast<std::size_t>(d)), cy(static_cast<std::size_t>(d));
        for (i64 e = a; e < b; ++e) {
          load(met[static_cast<std::size_t>(e)], y.data());
          image(y.data(), cy.data());
          square[static_cast<std::size_t>(e)] = squared_norm(y.data(), d);
          form[static_cast<std::size_t>(e)] = dot(y.data(), cy.data(), d);
        }
      });
      std::vector<double> sum_all;  // for sites whose shell is everything else
      for (i64 t : tied) {
        if (shell.ptr[item[t] + 1] - shell.ptr[item[t]] != n - 1) continue;
        sum_all.assign(static_cast<std::size_t>(d), 0.0);
        std::vector<double> row(static_cast<std::size_t>(d));
        for (i64 i = 0; i < n; ++i) {
          load(i, row.data());
          for (i64 h = 0; h < d; ++h) sum_all[static_cast<std::size_t>(h)] += row[static_cast<std::size_t>(h)];
        }
        break;
      }
      std::vector<double> term(tied.size());
      parallel_for(static_cast<i64>(tied.size()), grain, threads, [&](i64 a, i64 b, int) {
        std::vector<double> x(static_cast<std::size_t>(d)), cx(static_cast<std::size_t>(d)), mean(static_cast<std::size_t>(d)), other(static_cast<std::size_t>(d));
        for (i64 q = a; q < b; ++q) {
          // Mean over the shell of change^2 + 2 (x - y)' C (x - y).
          const i32 i = item[tied[static_cast<std::size_t>(q)]];
          load(i, x.data());
          const i64 lo = shell.ptr[i], hi = shell.ptr[i + 1];
          const double m = static_cast<double>(hi - lo);
          double first_moment = 0.0, second_moment = 0.0, forms = 0.0;
          const bool everything = hi - lo == n - 1 && !sum_all.empty();
          std::fill(mean.begin(), mean.end(), 0.0);
          for (i64 e = lo; e < hi; ++e) {
            const i32 j = shell.col[e];
            const std::size_t at = static_cast<std::size_t>(std::lower_bound(met.begin(), met.end(), j) - met.begin());
            first_moment += square[at];
            second_moment += square[at] * square[at];
            forms += form[at];
            if (everything) continue;
            load(j, other.data());
            for (i64 h = 0; h < d; ++h) mean[static_cast<std::size_t>(h)] += other[static_cast<std::size_t>(h)];
          }
          if (everything) {
            for (i64 h = 0; h < d; ++h) mean[static_cast<std::size_t>(h)] = sum_all[static_cast<std::size_t>(h)] - x[static_cast<std::size_t>(h)];
          }
          image(x.data(), cx.data());
          const double r2 = squared_norm(x.data(), d);
          const double move = r2 * r2 - 2.0 * r2 * (first_moment / m) + second_moment / m;
          const double spread = dot(x.data(), cx.data(), d) - 2.0 * dot(cx.data(), mean.data(), d) / m + forms / m;
          term[static_cast<std::size_t>(q)] = move + 2.0 * spread;
        }
      });
      for (std::size_t q = 0; q < tied.size(); ++q) beyond += w[static_cast<std::size_t>(tied[q])] * term[q];
    }
    const double cap = std::sqrt(direct + std::max(0.0, beyond));
    for (i64 t = 0; t < size; ++t) caps[item[t]] = cap;
  };
  // Large states need matrices of their own: one after another. The others go
  // side by side.
  const std::vector<i32> order = by_size(members);
  i64 large = 0;
  while (large < states && members.size(order[static_cast<std::size_t>(large)]) >= std::max<i64>(d, 256)) solve(order[static_cast<std::size_t>(large++)]);
  Pool::instance().run(states - large, threads, [&](i64 q, int) { solve(order[static_cast<std::size_t>(large + q)]); });
}

// ------------------------------------------------------- contact measure
struct Contacts {
  i64 n = 0;
  Buffer<i64> ptr;
  Buffer<u16> col;
  Buffer<double> w;
  Buffer<double> v;  // mean squared step at each site, in units of its mean
  double clock = 1.0;
  Csr view() const { return Csr{n, ptr.data(), col.data(), w.data()}; }
};

namespace detail {

inline double kernel(double excess, double scale) {
  if (scale > 0.0) return std::exp(-0.5 * (excess / scale));
  return excess == 0.0 ? 1.0 : 0.0;
}

// Reverse of a directed list structure; sources come out in ascending order.
struct Reverse {
  Buffer<i64> ptr;
  Buffer<u16> from;
  Buffer<i64> at;  // position of the original entry
};
inline Reverse reverse(i64 n, const i64* ptr, const u16* col) {
  Reverse r;
  r.ptr.reset(n + 1);
  for (i64 p = 0; p < ptr[n]; ++p) ++r.ptr[col[p] + 1];
  for (i64 i = 0; i < n; ++i) r.ptr[i + 1] += r.ptr[i];
  r.from.reset(std::max<i64>(1, ptr[n]));
  r.at.reset(std::max<i64>(1, ptr[n]));
  Buffer<i64> next(n);
  std::copy_n(r.ptr.data(), n, next.data());
  for (i64 i = 0; i < n; ++i) {
    for (i64 p = ptr[i]; p < ptr[i + 1]; ++p) {
      const i64 t = next[col[p]]++;
      r.from[t] = static_cast<u16>(i);
      r.at[t] = p;
    }
  }
  return r;
}

// Allocate the symmetric union of a sorted directed structure.
inline void unite(i64 n, const i64* ptr, const u16* col, const Reverse& back, Contacts& g, int threads) {
  g.n = n;
  g.ptr.reset(n + 1);
  parallel_for(n, 2048, threads, [&](i64 a, i64 b, int) {
    for (i64 i = a; i < b; ++i) {
      i64 p = ptr[i], q = back.ptr[i], both = 0;
      const i64 pe = ptr[i + 1], qe = back.ptr[i + 1];
      while (p < pe && q < qe) {
        const u16 x = col[p], y = back.from[q];
        both += x == y;
        p += x <= y;
        q += y <= x;
      }
      g.ptr[i + 1] = pe - ptr[i] + qe - back.ptr[i] - both;
    }
  });
  for (i64 i = 0; i < n; ++i) g.ptr[i + 1] += g.ptr[i];
  g.col.reset(std::max<i64>(1, g.ptr[n]));
  g.w.reset(std::max<i64>(1, g.ptr[n]));
  parallel_for(n, 2048, threads, [&](i64 a, i64 b, int) {
    for (i64 i = a; i < b; ++i) {
      std::set_union(col + ptr[i], col + ptr[i + 1], back.from.data() + back.ptr[i], back.from.data() + back.ptr[i + 1],
                     g.col.data() + g.ptr[i]);
    }
  });
}

inline i64 locate(const u16* col, i64 lo, i64 hi, u16 target) {
  const u16* p = std::lower_bound(col + lo, col + hi, target);
  return p != col + hi && *p == target ? p - col : -1;
}

inline void drop_zeros(Contacts& g) {
  i64 kept = 0, p = 0;
  for (i64 i = 0; i < g.n; ++i) {
    const i64 end = g.ptr[i + 1];
    for (; p < end; ++p) {
      if (g.w[p] == 0.0) continue;
      g.col[kept] = g.col[p];
      g.w[kept++] = g.w[p];
    }
    g.ptr[i + 1] = kept;
  }
}

}  // namespace detail

// Each contact weighs its two ends' masses. v_i is the mean squared step; the
// clock is the elapsed-time-weighted median of E[d^4] / E[d^2]^2 >= 1, the
// length-biased duration of a jump relative to its local mean.
inline void finish_contacts(Contacts& g, const Source& sites, const i64* count, int threads) {
  const i64 n = g.n;
  g.v.reset(n);
  Buffer<double> elapsed(n), ratio(n);
  ratio.fill(1.0);
  parallel_for(n, 256, threads, [&](i64 a, i64 b, int) {
    Gauge gauge(sites, sites);
    for (i64 i = a; i < b; ++i) {
      double degree = 0.0, second = 0.0, fourth = 0.0;
      gauge.stand(i);
      for (i64 p = g.ptr[i]; p < g.ptr[i + 1]; ++p) {
        const i64 j = g.col[p];
        if (p + 8 < g.ptr[i + 1]) gauge.expect(g.col[p + 8]);
        g.w[p] *= 0.5 * static_cast<double>(count[i] + count[j]);
        const double d2 = gauge(j);
        degree += g.w[p];
        second += g.w[p] * d2;
        fourth += g.w[p] * d2 * d2;
      }
      g.v[i] = degree > 0.0 ? second / degree : second;
      if (second > 0.0 && g.v[i] > 0.0) {
        ratio[i] = std::max(1.0, (fourth / g.v[i]) / second);
        elapsed[i] = second;
      }
    }
  });
  std::vector<i32> active;
  double total = 0.0;
  for (i64 i = 0; i < n; ++i) {
    if (elapsed[i] > 0.0) active.push_back(static_cast<i32>(i));
  }
  if (!active.empty()) {
    std::sort(active.begin(), active.end(), [&](i32 x, i32 y) { return ratio[x] < ratio[y] || (ratio[x] == ratio[y] && x < y); });
    for (i32 i : active) total += elapsed[i];
    auto median = [&](auto begin, auto end) {
      double sum = 0.0;
      double last = ratio[*(end - 1)];
      for (auto it = begin; it != end; ++it) {
        sum += elapsed[*it];
        if (sum >= 0.5 * total) return ratio[*it];
      }
      return last;
    };
    g.clock = 0.5 * (median(active.begin(), active.end()) + median(active.rbegin(), active.rend()));
  }
  double sum = 0.0;
  i64 moving = 0;
  for (i64 i = 0; i < n; ++i) {
    if (g.v[i] > 0.0) {
      sum += g.v[i];
      ++moving;
    }
  }
  const double mean = moving ? sum / static_cast<double>(moving) : 1.0;
  for (i64 i = 0; i < n; ++i) g.v[i] = g.v[i] > 0.0 ? g.v[i] / mean : 1.0;
}

// Assemble the measure from exact neighbour prefixes idx (n x stride).
//
// Without distance ties W_ij = K_ij + K_ji + sum_h K_ih K_jh on the union of
// the two directed lists. A shell of tied neighbours at the last radius has no
// first member; there W is the expectation over one uniform order of the shell
// shared by both ends.
inline void build_contacts(const Source& sites, const double* spread, const u16* idx, i64 stride, i64 columns, const Support& s,
                           Contacts& g, int threads) {
  const i64 n = sites.n, d = sites.d;
  Buffer<i64> sizes(n), start(n + 1);
  for (i64 i = 0; i < n; ++i) {
    sizes[i] = static_cast<i64>(std::ceil(s.width[i]));
    start[i + 1] = start[i] + sizes[i];
  }
  Buffer<double> excess(start[n]), first(n), last(n), middle(n), slack(n);
  std::atomic<bool> ties{false};
  const i64 d2_cap = std::min<i64>(stride, columns + 1);
  parallel_for(n, 512, threads, [&](i64 a, i64 b, int) {
    Gauge gauge(sites, sites);
    std::vector<double> d2(static_cast<std::size_t>(d2_cap)), x(static_cast<std::size_t>(d));
    for (i64 i = a; i < b; ++i) {
      load_normalized(sites, i, x.data());
      gauge.stand(i);
      const i64 m = sizes[i];
      const i64 lim = std::min<i64>(stride, m + 1);
      for (i64 t = 0; t < lim; ++t) {
        const i64 j = idx[i * stride + t];
        if (t + 8 < lim) gauge.expect(idx[i * stride + t + 8]);
        d2[static_cast<std::size_t>(t)] = gauge(j) + (spread ? spread[i] + spread[j] : 0.0);
      }
      first[i] = d2[0];
      last[i] = d2[static_cast<std::size_t>(m - 1)];
      for (i64 t = 0; t < m; ++t) excess[start[i] + t] = d2[static_cast<std::size_t>(t)] - d2[0];
      middle[i] = 0.5 * ((d2[static_cast<std::size_t>((m - 1) / 2)] - d2[0]) + (d2[static_cast<std::size_t>(m / 2)] - d2[0]));
      // Forward error of a direct difference of two centred rows.
      slack[i] = wilkinson_slack(d, std::sqrt(squared_norm(x.data(), d)), last[i]);
      for (i64 t = 1; t < lim; ++t) {
        const double hi_t = d2[static_cast<std::size_t>(t - 1)] + slack[i];
        if (d2[static_cast<std::size_t>(t)] <= hi_t + 2.0 * spacing(hi_t)) {
          ties.store(true, std::memory_order_relaxed);
          break;
        }
      }
    }
  });
  Buffer<double> caps(n);

  if (!ties.load()) {
    Buffer<i64> one(n + 1);
    Buffer<u16> nearest(n);
    for (i64 i = 0; i < n; ++i) {
      one[i + 1] = i + 1;
      nearest[i] = idx[i * stride];
    }
    resolution(sites, s, Shell{one.data(), nearest.data()}, first.data(), caps.data(), threads);
    // Kernel values follow their neighbour through a sort by id.
    Buffer<u16> col(start[n]);
    Buffer<double> k(start[n]);
    parallel_for(n, 1024, threads, [&](i64 a, i64 b, int) {
      std::vector<std::pair<u16, double>> row;
      for (i64 i = a; i < b; ++i) {
        const double scale = std::min(middle[i], caps[i]);
        row.clear();
        for (i64 t = 0; t < sizes[i]; ++t) row.emplace_back(idx[i * stride + t], detail::kernel(excess[start[i] + t], scale));
        std::sort(row.begin(), row.end());
        for (i64 t = 0; t < sizes[i]; ++t) {
          col[start[i] + t] = row[static_cast<std::size_t>(t)].first;
          k[start[i] + t] = row[static_cast<std::size_t>(t)].second;
        }
      }
    });
    excess.release();
    {
      const detail::Reverse back = detail::reverse(n, start.data(), col.data());
      detail::unite(n, start.data(), col.data(), back, g, threads);
    }
    std::vector<std::vector<double>> marks(static_cast<std::size_t>(std::max(1, threads)));
    std::atomic<bool> empty{false};
    parallel_for(n, 128, threads, [&](i64 a, i64 b, int slot) {
      std::vector<double>& mark = marks[static_cast<std::size_t>(slot)];
      if (mark.empty()) mark.assign(static_cast<std::size_t>(n), 0.0);
      for (i64 i = a; i < b; ++i) {
        mark[static_cast<std::size_t>(i)] = 1.0;
        for (i64 t = start[i]; t < start[i + 1]; ++t) mark[col[t]] = k[t];
        for (i64 p = g.ptr[i + 1]; p-- > g.ptr[i];) {
          const i64 j = g.col[p];
          if (j < i) break;  // written by the row that owns the pair
          double w = mark[static_cast<std::size_t>(j)];
          for (i64 t = start[j]; t < start[j + 1]; ++t) w += k[t] * mark[col[t]];
          g.w[p] = w;
          g.w[detail::locate(g.col.data(), g.ptr[j], g.ptr[j + 1], static_cast<u16>(i))] = w;
          if (w == 0.0) empty.store(true, std::memory_order_relaxed);
        }
        mark[static_cast<std::size_t>(i)] = 0.0;
        for (i64 t = start[i]; t < start[i + 1]; ++t) mark[col[t]] = 0.0;
      }
    });
    if (empty.load()) detail::drop_zeros(g);
    finish_contacts(g, sites, s.count, threads);
    return;
  }

  // Tied radii: gather the strict interior and the whole boundary shell.
  excess.release();
  std::vector<std::vector<u16>> ids(static_cast<std::size_t>(n));
  std::vector<std::vector<double>> squares(static_cast<std::size_t>(n));
  Buffer<double> reach(n);
  for (i64 i = 0; i < n; ++i) reach[i] = last[i] + slack[i];
  Buffer<i64> inside(n), tied(n), ptr(n + 1);
  Within(sites, Ranking{0, spread, spread}, reach.data(), threads).run([&](i64 i, const std::vector<u32>& id, const std::vector<double>& d2) {
    const double lo = last[i] - slack[i], hi = last[i] + slack[i];
    for (std::size_t t = 0; t < id.size(); ++t) {
      if (!(d2[t] <= hi)) continue;
      const bool in = d2[t] < lo;
      ids[static_cast<std::size_t>(i)].push_back(static_cast<u16>(id[t]));
      squares[static_cast<std::size_t>(i)].push_back(in ? d2[t] : last[i]);
      ++(in ? inside[i] : tied[i]);
    }
  });
  for (i64 i = 0; i < n; ++i) ptr[i + 1] = ptr[i] + static_cast<i64>(ids[static_cast<std::size_t>(i)].size());
  Buffer<u16> col(std::max<i64>(1, ptr[n]));
  Buffer<double> d2(std::max<i64>(1, ptr[n])), chance(std::max<i64>(1, ptr[n])), k(std::max<i64>(1, ptr[n])), overlap(std::max<i64>(1, ptr[n]));
  Buffer<i64> near(n + 1);
  std::vector<u16> closest;
  for (i64 i = 0; i < n; ++i) {
    std::copy(ids[static_cast<std::size_t>(i)].begin(), ids[static_cast<std::size_t>(i)].end(), col.data() + ptr[i]);
    std::copy(squares[static_cast<std::size_t>(i)].begin(), squares[static_cast<std::size_t>(i)].end(), d2.data() + ptr[i]);
    std::vector<u16>().swap(ids[static_cast<std::size_t>(i)]);
    std::vector<double>().swap(squares[static_cast<std::size_t>(i)]);
    for (i64 p = ptr[i]; p < ptr[i + 1]; ++p) {
      if (d2[p] <= first[i] + slack[i]) closest.push_back(col[p]);
    }
    if (static_cast<i64>(closest.size()) == near[i]) closest.push_back(col[ptr[i]]);
    near[i + 1] = static_cast<i64>(closest.size());
  }
  resolution(sites, s, Shell{near.data(), closest.data()}, first.data(), caps.data(), threads);
  Buffer<double> total(n), replace(n);
  parallel_for(n, 512, threads, [&](i64 a, i64 b, int) {
    for (i64 i = a; i < b; ++i) {
      const double wanted = static_cast<double>(std::max<i64>(0, sizes[i] - inside[i]));
      const double shell = static_cast<double>(tied[i]);
      const double scale = std::min(middle[i] <= slack[i] ? 0.0 : middle[i], caps[i]);
      const double p = shell > 0.0 && wanted > 0.0 ? wanted / shell : 0.0;
      // Two different members of one shell are drawn without replacement.
      replace[i] = shell > 1.0 && wanted > 0.0 ? ((wanted - 1.0) / (shell - 1.0)) / (wanted / shell) : 1.0;
      double sum = 0.0;
      for (i64 e = ptr[i]; e < ptr[i + 1]; ++e) {
        double excess_e = d2[e] - first[i];
        if (excess_e <= slack[i]) excess_e = 0.0;
        const bool bound = d2[e] == last[i];  // the interior is strictly closer
        k[e] = detail::kernel(excess_e, scale);
        chance[e] = bound ? p : 1.0;
        sum += k[e] * chance[e];
      }
      total[i] = sum;
    }
  });
  std::vector<std::vector<double>> marks(static_cast<std::size_t>(std::max(1, threads)));
  parallel_for(n, 64, threads, [&](i64 a, i64 b, int slot) {
    std::vector<double>& mark = marks[static_cast<std::size_t>(slot)];
    if (mark.empty()) mark.assign(static_cast<std::size_t>(2 * n), 0.0);
    double* plain = mark.data();
    double* other = mark.data() + n;
    for (i64 i = a; i < b; ++i) {
      const i64 lo = ptr[i], hi = ptr[i + 1];
      const bool uniform = hi - lo == n - 1 && tied[i] == n - 1;
      if (uniform) {  // every other site is equally far: a closed form
        const double level = k[lo] * chance[lo] * replace[i];
        for (i64 e = lo; e < hi; ++e) {
          const i64 j = col[e];
          const i64 back = detail::locate(col.data(), ptr[j], ptr[j + 1], static_cast<u16>(i));
          overlap[e] = level * (total[j] - (back < 0 ? 0.0 : k[back] * chance[back]));
        }
        continue;
      }
      for (i64 e = lo; e < hi; ++e) {
        const double h = k[e] * chance[e];
        const bool bound = d2[e] == last[i];  // the interior is strictly closer
        plain[col[e]] = h;
        other[col[e]] = bound ? h * replace[i] : h;
      }
      for (i64 e = lo; e < hi; ++e) {
        const i64 j = col[e];
        const bool bound = d2[e] == last[i];  // the interior is strictly closer
        const double* m = bound ? other : plain;
        double sum = 0.0;
        for (i64 f = ptr[j]; f < ptr[j + 1]; ++f) sum += k[f] * chance[f] * m[col[f]];
        overlap[e] = sum;
      }
      for (i64 e = lo; e < hi; ++e) plain[col[e]] = other[col[e]] = 0.0;
    }
  });
  marks.clear();
  detail::unite(n, ptr.data(), col.data(), detail::reverse(n, ptr.data(), col.data()), g, threads);
  std::atomic<bool> empty{false};
  parallel_for(n, 256, threads, [&](i64 a, i64 b, int) {
    for (i64 i = a; i < b; ++i) {
      for (i64 p = g.ptr[i]; p < g.ptr[i + 1]; ++p) {
        const i64 j = g.col[p];
        if (j < i) continue;
        const i64 e = detail::locate(col.data(), ptr[i], ptr[i + 1], static_cast<u16>(j));
        const i64 f = detail::locate(col.data(), ptr[j], ptr[j + 1], static_cast<u16>(i));
        const double pe = e < 0 ? 0.0 : chance[e], pf = f < 0 ? 0.0 : chance[f];
        const double de = e < 0 ? 0.0 : overlap[e], df = f < 0 ? 0.0 : overlap[f];
        double w = (e < 0 ? 0.0 : k[e] * pe) + (f < 0 ? 0.0 : k[f] * pf);
        w += std::min(pe, pf) * std::max(de, df) + std::max(0.0, pe - pf) * de + std::max(0.0, pf - pe) * df;
        g.w[p] = w;
        g.w[detail::locate(g.col.data(), g.ptr[j], g.ptr[j + 1], static_cast<u16>(i))] = w;
        if (w == 0.0) empty.store(true, std::memory_order_relaxed);
      }
    }
  });
  if (empty.load()) detail::drop_zeros(g);
  finish_contacts(g, sites, s.count, threads);
}

}  // namespace fissure
