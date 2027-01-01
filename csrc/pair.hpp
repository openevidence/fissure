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
#include "dense.hpp"

namespace fissure {

namespace detail {
// |a - b|^2 in eight lanes, matching dot() in base.hpp for vector-width invariance.
inline double squared_diff_norm(const double* a, const double* b, i64 n) {
  Eight acc{};
  i64 i = 0;
  for (; i + 8 <= n; i += 8) {
    const Eight d = Eight::load(a + i) - Eight::load(b + i);
    acc += d * d;
  }
  double s = acc.sum();
  for (; i < n; ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return s;
}
}  // namespace detail

struct Arrangement {
  i64 n = 0, k = 0, dim = 0;
  double uncertainty = 0.0, tot_d = 0.0, sigma_x = 0.0;
  Buffer<i64> start;       // sites of every proposal
  Buffer<i64> ptr;
  Buffer<u16> col;
  Buffer<double> energy, contact_area;
  Buffer<double> v;
  Buffer<double> rows;     // observations at every site
  Buffer<u16> home;        // proposal of every arranged site
  Buffer<double> inv_lam;  // inverse velocity-clock rate (d' B d) / (d' Q d) per edge
  Buffer<double> xc;       // n x dim centered & L2-normalized site coords (sum_t wt[t] ||xc_t||^2 = 1)
  Buffer<double> deg, wt;  // full-graph site degrees D_t and stationary weights pi_t = D_t / tot_d
  Buffer<i64> prop_deg;    // off-diagonal proposal degree (upper bound on per-proposal outgoing flux nnz)
  // Sums of the contacts of every site with every proposal it touches.
  Buffer<i64> near;
  Buffer<u16> block;
  Buffer<double> weight, heat, area;
  std::vector<double> flow;  // energy between proposals, k x k

  bool has_coords() const { return dim > 0 && sigma_x > 0.0 && std::isfinite(sigma_x) && xc.size() > 0; }

  Arrangement(const Csr& g, const double* variance, const i64* count, const i32* label, i64 blocks, int threads,
              const double* sites = nullptr, i64 dim_in = 0)
      : n(g.n), k(blocks) {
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
    home.reset(std::max<i64>(1, n));
    for (i64 b = 0; b < k; ++b) {
      for (i64 t = start[b]; t < start[b + 1]; ++t) home[t] = static_cast<u16>(b);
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
    prop_deg.reset(k);
    for (i64 a = 0; a < k; ++a) {
      i64 d_a = 0;
      const double* row = flow.data() + static_cast<std::size_t>(a * k);
      for (i64 b = 0; b < k; ++b) d_a += (b != a && row[b] > 0.0);
      prop_deg[a] = d_a;
    }
    inv_lam.reset(std::max<i64>(1, ptr[n]));
    inv_lam.fill(1.0);
    if (sites && dim_in > 0 && n > 1 && ptr[n] > 0) {
      deg.reset(n);
      parallel_for(n, 512, threads, [&](i64 a, i64 b, int) {
        for (i64 t = a; t < b; ++t) {
          double dsum = 0.0;
          const double vt = v[t];
          for (i64 p = ptr[t]; p < ptr[t + 1]; ++p) dsum += energy[p] * (0.5 * (vt + v[col[p]]));
          deg[t] = dsum;
        }
      });
      double total_deg = 0.0;
      for (i64 t = 0; t < n; ++t) total_deg += deg[t];
      if (total_deg > 0.0) {
        dim = dim_in;
        tot_d = total_deg;
        const std::size_t sd = static_cast<std::size_t>(dim);
        wt.reset(n);
        for (i64 t = 0; t < n; ++t) wt[t] = deg[t] / tot_d;

        // Deterministic fixed-chunk weighted mean of site coordinates.
        constexpr i64 kChunk = 256;
        const i64 chunks = (n + kChunk - 1) / kChunk;
        std::vector<double> chunk_mu(static_cast<std::size_t>(chunks) * sd, 0.0);
        parallel_for(chunks, 1, threads, [&](i64 ca, i64 cb, int) {
          for (i64 c = ca; c < cb; ++c) {
            const i64 lo = c * kChunk, hi = std::min(n, lo + kChunk);
            double* out_mu = chunk_mu.data() + static_cast<std::size_t>(c) * sd;
            for (i64 t = lo; t < hi; ++t) {
              const double w_t = wt[t];
              const double* row = sites + static_cast<i64>(from[t]) * dim;
              for (i64 h = 0; h < dim; ++h) out_mu[static_cast<std::size_t>(h)] += w_t * row[h];
            }
          }
        });
        std::vector<double> mu(sd, 0.0);
        for (i64 c = 0; c < chunks; ++c) {
          const double* cm = chunk_mu.data() + static_cast<std::size_t>(c) * sd;
          for (std::size_t h = 0; h < sd; ++h) mu[h] += cm[h];
        }
        chunk_mu.clear();
        chunk_mu.shrink_to_fit();

        xc.reset(n * dim);
        parallel_for(n, 256, threads, [&](i64 a, i64 b, int) {
          for (i64 t = a; t < b; ++t) {
            const double* row = sites + static_cast<i64>(from[t]) * dim;
            double* dst = xc.data() + static_cast<std::size_t>(t) * sd;
            for (i64 h = 0; h < dim; ++h) dst[static_cast<std::size_t>(h)] = row[h] - mu[static_cast<std::size_t>(h)];
          }
        });
        // Orthogonally invariant L2 RMS normalization: sigma_x = sqrt(sum_t wt[t] ||xc_t||^2).
        // Pre-scale by an exact power of two (frexp/ldexp) to prevent overflow/underflow at 1e+-200
        // with zero mantissa rounding error.
        std::vector<double> chunk_max(static_cast<std::size_t>(chunks), 0.0);
        parallel_for(chunks, 1, threads, [&](i64 ca, i64 cb, int) {
          for (i64 c = ca; c < cb; ++c) {
            const i64 lo = c * kChunk, hi = std::min(n, lo + kChunk);
            double mx = 0.0;
            for (i64 t = lo; t < hi; ++t) {
              const double* row = xc.data() + static_cast<std::size_t>(t) * sd;
              for (i64 h = 0; h < dim; ++h) {
                const double a = std::abs(row[h]);
                if (a > mx) mx = a;
              }
            }
            chunk_max[static_cast<std::size_t>(c)] = mx;
          }
        });
        double max_abs = 0.0;
        for (i64 c = 0; c < chunks; ++c) {
          if (chunk_max[static_cast<std::size_t>(c)] > max_abs) max_abs = chunk_max[static_cast<std::size_t>(c)];
        }
        sigma_x = 0.0;
        if (max_abs > 0.0 && std::isfinite(max_abs)) {
          int exp = 0;
          std::frexp(max_abs, &exp);
          exp = std::max(-1000, std::min(1000, exp));
          const double scale_down = std::ldexp(1.0, -exp);
          parallel_for(n, 256, threads, [&](i64 a, i64 b, int) {
            for (i64 t = a; t < b; ++t) {
              double* dst = xc.data() + static_cast<std::size_t>(t) * sd;
              for (i64 h = 0; h < dim; ++h) dst[static_cast<std::size_t>(h)] *= scale_down;
            }
          });
          std::vector<double> chunk_s2(static_cast<std::size_t>(chunks), 0.0);
          parallel_for(chunks, 1, threads, [&](i64 ca, i64 cb, int) {
            for (i64 c = ca; c < cb; ++c) {
              const i64 lo = c * kChunk, hi = std::min(n, lo + kChunk);
              double s2 = 0.0;
              for (i64 t = lo; t < hi; ++t) s2 += wt[t] * squared_norm(xc.data() + static_cast<std::size_t>(t) * sd, dim);
              chunk_s2[static_cast<std::size_t>(c)] = s2;
            }
          });
          double tot_s2 = 0.0;
          for (i64 c = 0; c < chunks; ++c) tot_s2 += chunk_s2[static_cast<std::size_t>(c)];
          const double s_scaled = std::sqrt(tot_s2);
          const double sig = std::ldexp(s_scaled, exp);
          if (s_scaled > 0.0 && std::isfinite(s_scaled) && std::isfinite(sig)) {
            sigma_x = sig;
            const double inv_s = 1.0 / s_scaled;
            parallel_for(n, 256, threads, [&](i64 a, i64 b, int) {
              for (i64 t = a; t < b; ++t) {
                double* dst = xc.data() + static_cast<std::size_t>(t) * sd;
                for (i64 h = 0; h < dim; ++h) dst[static_cast<std::size_t>(h)] *= inv_s;
              }
            });
          }
        }

        if (!(sigma_x > 0.0)) {
          // Constant sites: inv_lam remains 1.0 and has_coords() is false.
        } else if (dim <= 128) {
          // Low-D exact path (d <= 128 -> B and Q are <= 128 KB each!): zero slab buffers, minimal RAM under parallel _settle!
          const std::size_t dd = sd * sd;
          std::vector<double> mat_b(dd, 0.0), mat_q(dd, 0.0);
          // Every entry is one sum over the sites in ascending order, a tile of sites at a time;
          // the threads share the velocities of a tile, then the rows of both matrices.
          constexpr i64 kTile = 1024;
          std::vector<double> vel(static_cast<std::size_t>(std::min(n, kTile)) * sd);
          const i64 share = std::max<i64>(1, (dim + 4 * threads - 1) / (4 * threads));
          for (i64 first = 0; first < n; first += kTile) {
            const i64 last = std::min(n, first + kTile);
            parallel_for(last - first, 64, threads, [&](i64 a, i64 b, int) {
              for (i64 t = first + a; t < first + b; ++t) {
                const double dt = deg[static_cast<std::size_t>(t)];
                if (!(dt > 0.0)) continue;
                const double* xt = xc.data() + static_cast<std::size_t>(t) * sd;
                double* to = vel.data() + static_cast<std::size_t>(t - first) * sd;
                std::fill_n(to, sd, 0.0);
                for (i64 p = ptr[t]; p < ptr[t + 1]; ++p) {
                  const double wtu = energy[p] * (0.5 * (v[t] + v[col[p]]));
                  const double* xu = xc.data() + static_cast<std::size_t>(col[p]) * sd;
                  for (i64 h = 0; h < dim; ++h) to[h] += wtu * xu[h];
                }
                const double inv_dt = 1.0 / dt;
                for (i64 h = 0; h < dim; ++h) to[h] = xt[h] - to[h] * inv_dt;
              }
            });
            parallel_for(dim, share, threads, [&](i64 lo, i64 hi, int) {
              for (i64 t = first; t < last; ++t) {
                if (!(deg[static_cast<std::size_t>(t)] > 0.0)) continue;
                const double w_t = wt[static_cast<std::size_t>(t)];
                const double* xt = xc.data() + static_cast<std::size_t>(t) * sd;
                const double* vt = vel.data() + static_cast<std::size_t>(t - first) * sd;
                for (i64 i = lo; i < hi; ++i) {
                  const double wxi = w_t * xt[i], wvi = w_t * vt[i];
                  double* bi = mat_b.data() + static_cast<std::size_t>(i) * sd;
                  double* qi = mat_q.data() + static_cast<std::size_t>(i) * sd;
                  for (i64 j = 0; j < dim; ++j) {
                    bi[j] += wxi * vt[j];
                    qi[j] += wvi * vt[j];
                  }
                }
              }
            });
          }
          for (i64 i = 0; i < dim; ++i) {
            for (i64 j = i + 1; j < dim; ++j) {
              const std::size_t ij = static_cast<std::size_t>(i) * sd + static_cast<std::size_t>(j);
              const std::size_t ji = static_cast<std::size_t>(j) * sd + static_cast<std::size_t>(i);
              mat_b[ij] = mat_b[ji] = 0.5 * (mat_b[ij] + mat_b[ji]);
              mat_q[ij] = mat_q[ji] = 0.5 * (mat_q[ij] + mat_q[ji]);
            }
          }
          std::vector<double> bx(static_cast<std::size_t>(n) * sd), qx(static_cast<std::size_t>(n) * sd);
          product(xc.data(), n, dim, mat_b.data(), dim, bx.data(), threads);
          product(xc.data(), n, dim, mat_q.data(), dim, qx.data(), threads);
          parallel_for(n, 256, threads, [&](i64 a, i64 e, int) {
            for (i64 t = a; t < e; ++t) {
              const double* xt = xc.data() + static_cast<std::size_t>(t) * sd;
              const double* bxt = bx.data() + static_cast<std::size_t>(t) * sd;
              const double* qxt = qx.data() + static_cast<std::size_t>(t) * sd;
              for (i64 p = ptr[t]; p < ptr[t + 1]; ++p) {
                const i64 u = col[p];
                if (u == t) {
                  inv_lam[p] = 1.0;
                  continue;
                }
                const double* xu = xc.data() + static_cast<std::size_t>(u) * sd;
                const double* bxu = bx.data() + static_cast<std::size_t>(u) * sd;
                const double* qxu = qx.data() + static_cast<std::size_t>(u) * sd;
                double num = 0.0, den = 0.0;
                for (i64 h = 0; h < dim; ++h) {
                  const double dh = xt[h] - xu[h];
                  num += dh * (qxt[h] - qxu[h]);
                  den += dh * (bxt[h] - bxu[h]);
                }
                const double scale = std::max(1.0, std::abs(num));
                inv_lam[p] = (den > 1e-18 * scale) ? (den / std::max(num, 1e-18)) : 1.0;
              }
            }
          });
        } else if (n < dim && n <= 8192) {
          // Dual exact form for wide tables (n < d): zero d x d allocation, O(n^2 * d) via SIMD Gram!
          // G_xx = Xc Xc' (n x n), G_vx = (I - P) G_xx (n x n), txv = G_vx' (n x n).
          // For every edge (t, u):
          //   num = sum_k wt[k] * (txv[t, k] - txv[u, k])^2
          //   den = sum_k wt[k] * (G_xx[t, k] - G_xx[u, k]) * (txv[t, k] - txv[u, k])
          const std::size_t sn = static_cast<std::size_t>(n);
          std::vector<double> g_xx(sn * sn, 0.0);
          cross(xc.data(), n, xc.data(), n, dim, g_xx.data(), threads);

          std::vector<double> g_vx(sn * sn, 0.0);
          parallel_for(n, 64, threads, [&](i64 a, i64 b, int) {
            for (i64 t = a; t < b; ++t) {
              const double dt = deg[t];
              if (!(dt > 0.0)) continue;
              const double vt = v[t];
              const double inv_dt = 1.0 / dt;
              const double* row_t = g_xx.data() + static_cast<std::size_t>(t) * sn;
              double* out_t = g_vx.data() + static_cast<std::size_t>(t) * sn;
              for (i64 p = ptr[t]; p < ptr[t + 1]; ++p) {
                const i64 u = col[p];
                const double p_tu = (energy[p] * (0.5 * (vt + v[u]))) * inv_dt;
                const double* row_u = g_xx.data() + static_cast<std::size_t>(u) * sn;
                for (i64 k = 0; k < n; ++k) out_t[static_cast<std::size_t>(k)] += p_tu * row_u[static_cast<std::size_t>(k)];
              }
              for (i64 k = 0; k < n; ++k) out_t[static_cast<std::size_t>(k)] = row_t[static_cast<std::size_t>(k)] - out_t[static_cast<std::size_t>(k)];
            }
          });
          std::vector<double> txv(sn * sn);
          transpose(g_vx.data(), n, n, txv.data(), threads);
          g_vx.clear();
          g_vx.shrink_to_fit();

          parallel_for(n, 128, threads, [&](i64 a, i64 b, int) {
            for (i64 t = a; t < b; ++t) {
              const double* xxt = g_xx.data() + static_cast<std::size_t>(t) * sn;
              const double* xvt = txv.data() + static_cast<std::size_t>(t) * sn;
              for (i64 p = ptr[t]; p < ptr[t + 1]; ++p) {
                const i64 u = col[p];
                if (u == t) {
                  inv_lam[p] = 1.0;
                  continue;
                }
                const double* xxu = g_xx.data() + static_cast<std::size_t>(u) * sn;
                const double* xvu = txv.data() + static_cast<std::size_t>(u) * sn;
                double num = 0.0, den = 0.0;
                for (i64 k = 0; k < n; ++k) {
                  const double wk = wt[k];
                  const double dv = xvt[static_cast<std::size_t>(k)] - xvu[static_cast<std::size_t>(k)];
                  const double dx = xxt[static_cast<std::size_t>(k)] - xxu[static_cast<std::size_t>(k)];
                  num += wk * dv * dv;
                  den += wk * dx * dv;
                }
                const double scale = std::max(1.0, std::abs(num));
                inv_lam[p] = (den > 1e-18 * scale) ? (den / std::max(num, 1e-18)) : 1.0;
              }
            }
          });
        } else {
          // Primal zero-(d x d) column-slab SIMD form:
          // For slab S = Xc[:, c0:c0+b] (n x b, b <= 64):
          //   G = (1/T)(D - W) S,  V = D^{-1}(T G),  H = (1/T)(D - W) V
          //   B_slab = Xc' G (d x b),  Q_slab = Xc' H (d x b)  [both exact by symmetry of D - W!]
          //   BX_slab = Xc B_slab (n x b),  QX_slab = Xc Q_slab (n x b)
          // Accumulate edge num/den across slabs without ever allocating a d x d matrix!
          const i64 kSlab = std::min<i64>(64, dim);
          constexpr i64 kRowTile = 4096;
          std::vector<double> edge_num(static_cast<std::size_t>(ptr[n]), 0.0);
          std::vector<double> edge_den(static_cast<std::size_t>(ptr[n]), 0.0);
          std::vector<double> g_slab(static_cast<std::size_t>(n * kSlab));
          std::vector<double> v_slab(static_cast<std::size_t>(n * kSlab));
          std::vector<double> h_slab(static_cast<std::size_t>(n * kSlab));
          std::vector<double> gh_t(static_cast<std::size_t>(2 * kSlab * n));
          std::vector<double> bq_t(static_cast<std::size_t>(2 * kSlab * dim));
          std::vector<double> bq(static_cast<std::size_t>(dim * 2 * kSlab));
          std::vector<double> bqx(static_cast<std::size_t>(n * 2 * kSlab));

          for (i64 c0 = 0; c0 < dim; c0 += kSlab) {
            const i64 b = std::min(kSlab, dim - c0);
            const std::size_t sb = static_cast<std::size_t>(b);
            // 1. G_slab = (1/T)(D - W) Xc[:, c0:c0+b] and V_slab = D^{-1}(T G_slab)
            parallel_for(n, 256, threads, [&](i64 a, i64 e, int) {
              for (i64 t = a; t < e; ++t) {
                const double dt = deg[t];
                double* gt = g_slab.data() + static_cast<std::size_t>(t) * sb;
                double* vt_out = v_slab.data() + static_cast<std::size_t>(t) * sb;
                if (!(dt > 0.0)) {
                  std::fill_n(gt, sb, 0.0);
                  std::fill_n(vt_out, sb, 0.0);
                  continue;
                }
                const double v_t = v[t];
                const double* xt = xc.data() + static_cast<std::size_t>(t) * sd + static_cast<std::size_t>(c0);
                for (i64 h = 0; h < b; ++h) gt[static_cast<std::size_t>(h)] = dt * xt[static_cast<std::size_t>(h)];
                for (i64 p = ptr[t]; p < ptr[t + 1]; ++p) {
                  const i64 u = col[p];
                  const double wtu = energy[p] * (0.5 * (v_t + v[u]));
                  const double* xu = xc.data() + static_cast<std::size_t>(u) * sd + static_cast<std::size_t>(c0);
                  for (i64 h = 0; h < b; ++h) gt[static_cast<std::size_t>(h)] -= wtu * xu[static_cast<std::size_t>(h)];
                }
                const double inv_dt = 1.0 / dt, inv_tot = 1.0 / tot_d;
                for (i64 h = 0; h < b; ++h) {
                  vt_out[static_cast<std::size_t>(h)] = gt[static_cast<std::size_t>(h)] * inv_dt;
                  gt[static_cast<std::size_t>(h)] *= inv_tot;
                }
              }
            });
            // 2. H_slab = (1/T)(D - W) V_slab
            parallel_for(n, 256, threads, [&](i64 a, i64 e, int) {
              for (i64 t = a; t < e; ++t) {
                const double dt = deg[t];
                double* ht = h_slab.data() + static_cast<std::size_t>(t) * sb;
                if (!(dt > 0.0)) {
                  std::fill_n(ht, sb, 0.0);
                  continue;
                }
                const double v_t = v[t];
                const double* vt_in = v_slab.data() + static_cast<std::size_t>(t) * sb;
                for (i64 h = 0; h < b; ++h) ht[static_cast<std::size_t>(h)] = dt * vt_in[static_cast<std::size_t>(h)];
                for (i64 p = ptr[t]; p < ptr[t + 1]; ++p) {
                  const i64 u = col[p];
                  const double wtu = energy[p] * (0.5 * (v_t + v[u]));
                  const double* vu = v_slab.data() + static_cast<std::size_t>(u) * sb;
                  for (i64 h = 0; h < b; ++h) ht[static_cast<std::size_t>(h)] -= wtu * vu[static_cast<std::size_t>(h)];
                }
                const double inv_tot = 1.0 / tot_d;
                for (i64 h = 0; h < b; ++h) ht[static_cast<std::size_t>(h)] *= inv_tot;
              }
            });
            // 3. [B_slab'; Q_slab'] (2b x d) = [G_slab'; H_slab'] (2b x n) * Xc (n x d), streamed in row tiles to bound RAM!
            transpose(g_slab.data(), n, b, gh_t.data(), threads);
            transpose(h_slab.data(), n, b, gh_t.data() + static_cast<std::size_t>(b * n), threads);
            std::fill_n(bq_t.data(), static_cast<std::size_t>(2 * b * dim), 0.0);
            std::vector<double> tile_buf(static_cast<std::size_t>(2 * b * dim));
            for (i64 r0 = 0; r0 < n; r0 += kRowTile) {
              const i64 m_r = std::min(kRowTile, n - r0);
              std::vector<double> gh_sub(static_cast<std::size_t>(2 * b * m_r));
              for (i64 row_i = 0; row_i < 2 * b; ++row_i) {
                std::copy_n(gh_t.data() + static_cast<std::size_t>(row_i * n + r0), static_cast<std::size_t>(m_r),
                            gh_sub.data() + static_cast<std::size_t>(row_i * m_r));
              }
              product(gh_sub.data(), 2 * b, m_r, xc.data() + static_cast<std::size_t>(r0) * sd, dim, tile_buf.data(), threads);
              for (std::size_t idx = 0; idx < static_cast<std::size_t>(2 * b * dim); ++idx) bq_t[idx] += tile_buf[idx];
            }
            // 4. [BX_slab, QX_slab] (n x 2b) = Xc (n x d) * [B_slab, Q_slab] (d x 2b)
            transpose(bq_t.data(), 2 * b, dim, bq.data(), threads);
            product(xc.data(), n, dim, bq.data(), 2 * b, bqx.data(), threads);

            // 5. Accumulate edge_den and edge_num for slab [c0, c0 + b)
            const std::size_t s2b = static_cast<std::size_t>(2 * b);
            parallel_for(n, 256, threads, [&](i64 a, i64 e, int) {
              for (i64 t = a; t < e; ++t) {
                const double* xt = xc.data() + static_cast<std::size_t>(t) * sd + static_cast<std::size_t>(c0);
                const double* bxt = bqx.data() + static_cast<std::size_t>(t) * s2b;
                const double* qxt = bxt + sb;
                for (i64 p = ptr[t]; p < ptr[t + 1]; ++p) {
                  const i64 u = col[p];
                  if (u == t) continue;
                  const double* xu = xc.data() + static_cast<std::size_t>(u) * sd + static_cast<std::size_t>(c0);
                  const double* bxu = bqx.data() + static_cast<std::size_t>(u) * s2b;
                  const double* qxu = bxu + sb;
                  double dn = 0.0, dd = 0.0;
                  for (i64 h = 0; h < b; ++h) {
                    const double dh = xt[static_cast<std::size_t>(h)] - xu[static_cast<std::size_t>(h)];
                    dd += dh * (bxt[static_cast<std::size_t>(h)] - bxu[static_cast<std::size_t>(h)]);
                    dn += dh * (qxt[static_cast<std::size_t>(h)] - qxu[static_cast<std::size_t>(h)]);
                  }
                  edge_den[static_cast<std::size_t>(p)] += dd;
                  edge_num[static_cast<std::size_t>(p)] += dn;
                }
              }
            });
          }
          parallel_for(n, 512, threads, [&](i64 a, i64 e, int) {
            for (i64 t = a; t < e; ++t) {
              for (i64 p = ptr[t]; p < ptr[t + 1]; ++p) {
                if (col[p] == t) {
                  inv_lam[p] = 1.0;
                  continue;
                }
                const double num = edge_num[static_cast<std::size_t>(p)];
                const double den = edge_den[static_cast<std::size_t>(p)];
                const double scale = std::max(1.0, std::abs(num));
                inv_lam[p] = (den > 1e-18 * scale) ? (den / std::max(num, 1e-18)) : 1.0;
              }
            }
          });
        }
      }
    }
  }

  i64 contacts(i64 b) const { return ptr[start[b + 1]] - ptr[start[b]]; }
};

struct PairGeometry {
  double residual;     // boundary conductance times resistance, minus one
  double conductance;  // energy crossing the boundary
  double perimeter;    // width of the passage per unit of transported charge
  double mass;         // harmonic volume of the pair
};

struct MouthContext {
  const double* s_col = nullptr;  // site t has dipole projection s_col[t * s_stride]
  i64 s_stride = 0;
  double den_s = 0.0;
  double two_num_b = 0.0;
  double mu_s = 0.0;
  double mass = 0.0;
  bool has_dipole = false;
  std::vector<std::pair<i32, double>>* out_flux = nullptr;  // optional normalized sparse outgoing flux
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
    mouth_ctx_ = nullptr;
    return measure(threads);
  }

  // One block against all others that conduct, taken together as one conductor
  // without end. The walk starts anywhere in the block and leaves through its
  // contacts with them; what lies beyond the mouth does not matter.
  PairGeometry mouth(const i32* block, i64 blocks, const u8* conducts, int threads, const MouthContext* ctx = nullptr) {
    plan(block, blocks, nullptr, 0);
    for (i64 b = 0; b < g_.k; ++b) {
      if (conducts[b] && !side_[static_cast<std::size_t>(b)]) side_[static_cast<std::size_t>(b)] = 2;
    }
    alone_ = true;
    mouth_ctx_ = ctx;
    const PairGeometry out = measure(threads);
    mouth_ctx_ = nullptr;
    return out;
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
    if (alone_) {  // one-pass variance-capped velocity-clock exit balance from the solved voltage
      if (mouth_ctx_ && mouth_ctx_->out_flux && seg_flux_.size() < segment_.size()) seg_flux_.resize(segment_.size());
      Pool::instance().team(threads, [&](int rank, int size, Barrier& barrier) {
        const auto [begin, end] = share(load_, rank, size);
        const Member me{rank, begin, end, barrier};
        voltage(me);
        const double walked_unit = mouth_clock(me, 1.0 + out.residual, mouth_ctx_);
        if (!rank) out.perimeter = walked_unit;
      });
      if (error_) std::rethrow_exception(error_);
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

  // Variance-capped velocity-clock exit balance for a single block (side == 1)
  // against all conducting neighbours (side == 2), reusing the CG voltage.
  double mouth_clock(const Member& me, double H, const MouthContext* ctx) {
    double* wide = wide_.data();
    const double* x = x_.data();
    const bool has_dip = ctx && ctx->has_dipole && ctx->s_col != nullptr;
    const bool want_flux = ctx && ctx->out_flux != nullptr;
    const double* s_col = has_dip ? ctx->s_col : nullptr;
    const i64 s_stride = has_dip ? ctx->s_stride : 0;
    each(me, [&](const Segment& e, i64) {
      for (i64 i = e.lo; i < e.hi; ++i) wide[e.base + i] = x[i];
    });
    me.barrier.wait();
    each(me, [&](const Segment& e, i64 q) {
      double p_in = 0.0, j_in = 0.0, j_out_base = 0.0, j_out_fb = 0.0, exit_step2 = 0.0;
      double s_in_num = 0.0, b_in_num = 0.0, b_cross_num = 0.0;
      auto* sf = want_flux ? &seg_flux_[static_cast<std::size_t>(q)] : nullptr;
      if (sf) sf->clear();
      for (i64 i = e.lo; i < e.hi; ++i) {
        const i64 t = e.base + i;
        const double xt = wide[t];
        const double vt = g_.v[t];
        const double st_val = has_dip ? s_col[t * s_stride] : 0.0;
        if (has_dip && n_ > 1) {
          const double ds_m = st_val - ctx->mu_s;
          s_in_num += g_.deg[t] * ds_m * ds_m;
        }
        i32 run_h = -1;
        double run_f = 0.0;
        for (i64 p = g_.ptr[t]; p < g_.ptr[t + 1]; ++p) {
          const i64 u = g_.col[p];
          if (u == t) continue;
          const double e_tu = g_.energy[p];
          const double inv_l = g_.inv_lam[p];
          const u16 h_u = g_.home[u];
          const u8 s_u = side_[static_cast<std::size_t>(h_u)];
          if (s_u == 1) {
            const double w_tu = e_tu * (0.5 * (vt + g_.v[u]));
            p_in += w_tu * inv_l;
            if (t < u) {
              const double diff = xt - wide[u];
              j_in += e_tu * inv_l * diff * diff;
              if (has_dip) {
                const double ds = st_val - s_col[u * s_stride];
                b_in_num += w_tu * ds * ds;
              }
            }
          } else if (s_u == 2) {
            const double f_tu = e_tu * xt * xt;
            j_out_base += f_tu;
            j_out_fb += f_tu * inv_l;
            if (has_dip) {
              const double ds = st_val - s_col[u * s_stride];
              const double ds2 = ds * ds;
              exit_step2 += f_tu * ds2;
              b_cross_num += (e_tu * (0.5 * (vt + g_.v[u]))) * ds2;
            }
            if (sf && f_tu > 0.0) {
              if (static_cast<i32>(h_u) == run_h) {
                run_f += f_tu;
              } else {
                if (run_h >= 0) sf->emplace_back(static_cast<u16>(run_h), run_f);
                run_h = static_cast<i32>(h_u);
                run_f = f_tu;
              }
            }
          }
        }
        if (sf && run_h >= 0) sf->emplace_back(static_cast<u16>(run_h), run_f);
      }
      auto& slot = sums_[0][static_cast<std::size_t>(q)];
      slot[0] = p_in;
      slot[1] = j_in;
      slot[2] = j_out_base;
      slot[3] = j_out_fb;
      slot[4] = exit_step2;
      auto& slot1 = sums_[1][static_cast<std::size_t>(q)];
      slot1[0] = s_in_num;
      slot1[1] = b_in_num;
      slot1[2] = b_cross_num;
    });
    me.barrier.wait();
    each(me, [&](const Segment& e, i64) {
      for (i64 i = e.lo; i < e.hi; ++i) wide[e.base + i] = 0.0;
    });
    me.barrier.wait();
    if (me.rank) return 0.0;
    const double p_hy = over_all(0, 0);
    const double j_in = over_all(0, 1);
    const double j_out_base = over_all(0, 2);
    const double j_out_fb = over_all(0, 3);
    const double exit_step2 = over_all(0, 4);
    const double s_in_num = over_all(1, 0);
    const double b_in_num = over_all(1, 1);
    const double b_cross_num = over_all(1, 2);
    double j_out = j_out_fb;
    if (has_dip && j_out_base > 0.0 && ctx->den_s > 0.0 && ctx->two_num_b > 1e-18 * ctx->den_s) {
      const double e_step2 = exit_step2 / j_out_base;
      if (e_step2 > 1e-18 * ctx->den_s) {
        const double il_tau = std::min(2.0 * ctx->den_s, e_step2) / ctx->two_num_b;
        const double inv_m = (ctx->mass > 0.0) ? (1.0 / ctx->mass) : 0.0;
        const double s_in_a = s_in_num * inv_m;
        const double b_in_a = b_in_num * inv_m;
        const double b_cross_a = b_cross_num * inv_m;
        const double b_tot_a = b_in_a + b_cross_a;
        const double il_exit = (b_tot_a > 1e-18 * ctx->den_s) ? std::min(il_tau, (s_in_a + b_cross_a * il_tau) / b_tot_a) : il_tau;
        if (il_exit > 0.0 && std::isfinite(il_exit)) j_out = il_exit * j_out_base;
      }
    }
    if (want_flux) {
      ctx->out_flux->clear();
      if (j_out_base > 0.0) {
        if (static_cast<i64>(prop_flux_.size()) < g_.k) prop_flux_.assign(static_cast<std::size_t>(g_.k), 0.0);
        touched_.clear();
        for (std::size_t seg = 0; seg < segment_.size(); ++seg) {
          for (const auto& [h, fv] : seg_flux_[seg]) {
            if (prop_flux_[h] == 0.0) touched_.push_back(h);
            prop_flux_[h] += fv;
          }
        }
        std::sort(touched_.begin(), touched_.end());
        ctx->out_flux->reserve(touched_.size());
        const double inv_base = 1.0 / j_out_base;
        for (u16 h : touched_) {
          ctx->out_flux->emplace_back(static_cast<i32>(h), prop_flux_[h] * inv_base);
          prop_flux_[h] = 0.0;
        }
      }
    }
    const double j_hy = j_in + j_out;
    if (!(j_hy > 0.0)) return p_hy > 0.0 ? kInf : 0.0;
    return (H * H) * (p_hy / j_hy);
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
  const MouthContext* mouth_ctx_ = nullptr;
  std::vector<std::vector<std::pair<u16, double>>> seg_flux_;
  std::vector<double> prop_flux_;
  std::vector<u16> touched_;
};

// The arranged graph and the scratch of every thread that works on it.
class Solver {
 public:
  Solver(const Csr& g, const double* v, const i64* count, const i32* label, i64 k, int threads, bool device = false,
         const double* sites = nullptr, i64 dim = 0)
      : graph_(g, v, count, label, k, threads, sites, dim) {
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
    mouth_exits_impl(count, start, blocks, conducts, out, 4, 0, nullptr, nullptr, nullptr, threads);
  }

  i64 flux_room(i64 count, const i64* start, const i32* blocks) const {
    i64 total = 0;
    for (i64 q = 0; q < count; ++q) {
      i64 deg = 0;
      for (i64 p = start[q]; p < start[q + 1]; ++p) deg += graph_.prop_deg[blocks[p]];
      total += std::min(graph_.k, deg);
    }
    return total;
  }

  i64 mouth_exits(i64 count, const i64* start, const i32* blocks, const u8* conducts, double* out, i64 room, i64* flux_ptr, i32* flux_col,
                  double* flux_val, int threads) {
    return mouth_exits_impl(count, start, blocks, conducts, out, 5, room, flux_ptr, flux_col, flux_val, threads);
  }

  // More threads than one per 2^15 contacts do not pay: passing the updated
  // vector between processors costs more than the arithmetic it saves.
  static constexpr i64 kPerThread = i64{1} << 15;

 private:
  i64 mouth_exits_impl(i64 count, const i64* start, const i32* blocks, const u8* conducts, double* out, i64 out_stride, i64 room, i64* flux_ptr,
                       i32* flux_col, double* flux_val, int threads) {
    if (count <= 0) {
      if (flux_ptr) flux_ptr[0] = 0;
      return 0;
    }
    if (static_cast<int>(pair_.size()) < threads) pair_.resize(static_cast<std::size_t>(threads));
    const bool want_flux = flux_ptr != nullptr;
    const bool has_coords = graph_.has_coords();
    const i64 n = graph_.n, dim = graph_.dim;
    const std::size_t sd = static_cast<std::size_t>(dim);
    std::vector<std::vector<std::pair<i32, double>>> per_query_flux(want_flux ? static_cast<std::size_t>(count) : 0);

    constexpr i64 kSlab = 64;
    constexpr i64 kChunk = 256;
    const i64 chunks = (n + kChunk - 1) / kChunk;

    struct Range {
      i64 lo, hi;
    };
    auto build_ranges = [&](i64 q, std::vector<Range>& ranges) {
      ranges.clear();
      for (i64 p = start[q]; p < start[q + 1]; ++p) {
        const i64 first = graph_.start[blocks[p]], last = graph_.start[blocks[p] + 1];
        for (i64 t = first; t < last; t += kChunk) ranges.push_back({t, std::min(last, t + kChunk)});
      }
    };

    for (i64 q0 = 0; q0 < count; q0 += kSlab) {
      const i64 b = std::min(kSlab, count - q0);
      const std::size_t sb = static_cast<std::size_t>(b);
      std::vector<double> var_pi(sb, 0.0);
      std::vector<double> mu_s(sb, 0.0);
      std::vector<double> mass_q(sb, 0.0);
      std::vector<u8> has_dip(sb, 0);
      std::vector<double> dipoles(has_coords ? sb * sd : 0, 0.0);

      if (has_coords) {
        const double sig2 = graph_.sigma_x * graph_.sigma_x;
        if (b == 1) {
          std::vector<Range> ranges;
          build_ranges(q0, ranges);
          const i64 nr = static_cast<i64>(ranges.size());
          double* mu_q = dipoles.data();
          if (nr == 1 && ranges[0].hi - ranges[0].lo == 1) {
            const i64 t0 = ranges[0].lo;
            if (graph_.deg[t0] > 0.0) {
              mass_q[0] = graph_.deg[t0];
              std::copy_n(graph_.xc.data() + static_cast<std::size_t>(t0) * sd, sd, mu_q);
              var_pi[0] = 0.0;
              const double mu_norm2 = squared_norm(mu_q, dim);
              if (mu_norm2 > 0.0) {
                const double norm = std::sqrt(mu_norm2);
                mu_s[0] = norm;
                const double inv_norm = 1.0 / norm;
                for (std::size_t h = 0; h < sd; ++h) mu_q[h] *= inv_norm;
                has_dip[0] = 1;
              }
            }
          } else {
            std::vector<double> r_mass(static_cast<std::size_t>(nr), 0.0);
            std::vector<double> r_mu(static_cast<std::size_t>(nr) * sd, 0.0);
            parallel_for(nr, 1, threads, [&](i64 ra, i64 rb, int) {
              for (i64 r = ra; r < rb; ++r) {
                double m_r = 0.0;
                double* mu_r = r_mu.data() + static_cast<std::size_t>(r) * sd;
                for (i64 t = ranges[static_cast<std::size_t>(r)].lo; t < ranges[static_cast<std::size_t>(r)].hi; ++t) {
                  const double dt = graph_.deg[t];
                  m_r += dt;
                  const double* xt = graph_.xc.data() + static_cast<std::size_t>(t) * sd;
                  for (i64 h = 0; h < dim; ++h) mu_r[static_cast<std::size_t>(h)] += dt * xt[h];
                }
                r_mass[static_cast<std::size_t>(r)] = m_r;
              }
            });
            double mass = 0.0;
            for (i64 r = 0; r < nr; ++r) {
              mass += r_mass[static_cast<std::size_t>(r)];
              const double* mu_r = r_mu.data() + static_cast<std::size_t>(r) * sd;
              for (std::size_t h = 0; h < sd; ++h) mu_q[h] += mu_r[h];
            }
            if (mass > 0.0) {
              mass_q[0] = mass;
              const double inv_m = 1.0 / mass;
              for (std::size_t h = 0; h < sd; ++h) mu_q[h] *= inv_m;
              std::vector<double> r_var(static_cast<std::size_t>(nr), 0.0);
              parallel_for(nr, 1, threads, [&](i64 ra, i64 rb, int) {
                for (i64 r = ra; r < rb; ++r) {
                  double v_r = 0.0;
                  for (i64 t = ranges[static_cast<std::size_t>(r)].lo; t < ranges[static_cast<std::size_t>(r)].hi; ++t) {
                    v_r += graph_.deg[t] * detail::squared_diff_norm(graph_.xc.data() + static_cast<std::size_t>(t) * sd, mu_q, dim);
                  }
                  r_var[static_cast<std::size_t>(r)] = v_r;
                }
              });
              double var_sum = 0.0;
              for (i64 r = 0; r < nr; ++r) var_sum += r_var[static_cast<std::size_t>(r)];
              const double var_scaled = var_sum * inv_m;
              if (var_scaled > 0.0) {
                if (std::isfinite(sig2)) {
                  var_pi[0] = sig2 * var_scaled;
                } else {
                  const double std_pi = graph_.sigma_x * std::sqrt(var_scaled);
                  var_pi[0] = std_pi * std_pi;
                }
              } else {
                var_pi[0] = 0.0;
              }
              const double mu_norm2 = squared_norm(mu_q, dim);
              const double rms2 = var_scaled + mu_norm2;
              if (mu_norm2 > 1e-18 * rms2) {
                const double norm = std::sqrt(mu_norm2);
                mu_s[0] = norm;
                const double inv_norm = 1.0 / norm;
                for (std::size_t h = 0; h < sd; ++h) mu_q[h] *= inv_norm;
                has_dip[0] = 1;
              }
            }
          }
        } else {
          parallel_for(b, 1, threads, [&](i64 ca, i64 cb, int) {
            std::vector<Range> ranges;
            std::vector<double> tmp_mu(sd);
            for (i64 c = ca; c < cb; ++c) {
              build_ranges(q0 + c, ranges);
              double* mu_q = dipoles.data() + static_cast<std::size_t>(c) * sd;
              if (ranges.size() == 1 && ranges[0].hi - ranges[0].lo == 1) {
                const i64 t0 = ranges[0].lo;
                if (graph_.deg[t0] > 0.0) {
                  mass_q[static_cast<std::size_t>(c)] = graph_.deg[t0];
                  std::copy_n(graph_.xc.data() + static_cast<std::size_t>(t0) * sd, sd, mu_q);
                  var_pi[static_cast<std::size_t>(c)] = 0.0;
                  const double mu_norm2 = squared_norm(mu_q, dim);
                  if (mu_norm2 > 0.0) {
                    const double norm = std::sqrt(mu_norm2);
                    mu_s[static_cast<std::size_t>(c)] = norm;
                    const double inv_norm = 1.0 / norm;
                    for (std::size_t h = 0; h < sd; ++h) mu_q[h] *= inv_norm;
                    has_dip[static_cast<std::size_t>(c)] = 1;
                  }
                }
                continue;
              }
              double mass = 0.0;
              for (const Range& rg : ranges) {
                double m_r = 0.0;
                std::fill(tmp_mu.begin(), tmp_mu.end(), 0.0);
                for (i64 t = rg.lo; t < rg.hi; ++t) {
                  const double dt = graph_.deg[t];
                  m_r += dt;
                  const double* xt = graph_.xc.data() + static_cast<std::size_t>(t) * sd;
                  for (i64 h = 0; h < dim; ++h) tmp_mu[static_cast<std::size_t>(h)] += dt * xt[h];
                }
                mass += m_r;
                for (std::size_t h = 0; h < sd; ++h) mu_q[h] += tmp_mu[h];
              }
              if (mass > 0.0) {
                mass_q[static_cast<std::size_t>(c)] = mass;
                const double inv_m = 1.0 / mass;
                for (std::size_t h = 0; h < sd; ++h) mu_q[h] *= inv_m;
                double var_sum = 0.0;
                for (const Range& rg : ranges) {
                  double v_r = 0.0;
                  for (i64 t = rg.lo; t < rg.hi; ++t) {
                    v_r += graph_.deg[t] * detail::squared_diff_norm(graph_.xc.data() + static_cast<std::size_t>(t) * sd, mu_q, dim);
                  }
                  var_sum += v_r;
                }
                const double var_scaled = var_sum * inv_m;
                if (var_scaled > 0.0) {
                  if (std::isfinite(sig2)) {
                    var_pi[static_cast<std::size_t>(c)] = sig2 * var_scaled;
                  } else {
                    const double std_pi = graph_.sigma_x * std::sqrt(var_scaled);
                    var_pi[static_cast<std::size_t>(c)] = std_pi * std_pi;
                  }
                } else {
                  var_pi[static_cast<std::size_t>(c)] = 0.0;
                }
                const double mu_norm2 = squared_norm(mu_q, dim);
                const double rms2 = var_scaled + mu_norm2;
                if (mu_norm2 > 1e-18 * rms2) {
                  const double norm = std::sqrt(mu_norm2);
                  mu_s[static_cast<std::size_t>(c)] = norm;
                  const double inv_norm = 1.0 / norm;
                  for (std::size_t h = 0; h < sd; ++h) mu_q[h] *= inv_norm;
                  has_dip[static_cast<std::size_t>(c)] = 1;
                }
              }
            }
          });
        }
      }

      std::vector<i64> active_col(sb, -1);
      i64 active_b = 0;
      for (i64 c = 0; c < b; ++c) {
        if (has_dip[static_cast<std::size_t>(c)]) active_col[static_cast<std::size_t>(c)] = active_b++;
      }
      std::vector<double> s_slab, den_s, two_num_b;
      if (active_b > 0) {
        const std::size_t sab = static_cast<std::size_t>(active_b);
        std::vector<double> u_slab(sd * sab);
        for (i64 c = 0; c < b; ++c) {
          const i64 col_i = active_col[static_cast<std::size_t>(c)];
          if (col_i < 0) continue;
          const double* u = dipoles.data() + static_cast<std::size_t>(c) * sd;
          for (i64 h = 0; h < dim; ++h) u_slab[static_cast<std::size_t>(h) * sab + static_cast<std::size_t>(col_i)] = u[h];
        }
        s_slab.resize(static_cast<std::size_t>(n) * sab);
        product(graph_.xc.data(), n, dim, u_slab.data(), active_b, s_slab.data(), threads);

        std::vector<double> chunk_den(static_cast<std::size_t>(chunks) * sab, 0.0);
        std::vector<double> chunk_b(static_cast<std::size_t>(chunks) * sab, 0.0);
        parallel_for(chunks, 1, threads, [&](i64 ca, i64 cb, int) {
          for (i64 ch = ca; ch < cb; ++ch) {
            const i64 lo = ch * kChunk, hi = std::min(n, lo + kChunk);
            double* cd = chunk_den.data() + static_cast<std::size_t>(ch) * sab;
            double* cbn = chunk_b.data() + static_cast<std::size_t>(ch) * sab;
            for (i64 t = lo; t < hi; ++t) {
              const double wt_t = graph_.wt[t];
              const double vt = graph_.v[t];
              const double* st = s_slab.data() + static_cast<std::size_t>(t) * sab;
              for (i64 col_i = 0; col_i < active_b; ++col_i) cd[static_cast<std::size_t>(col_i)] += wt_t * st[col_i] * st[col_i];
              for (i64 p = graph_.ptr[t]; p < graph_.ptr[t + 1]; ++p) {
                const i64 u = graph_.col[p];
                if (u == t) continue;
                const double w_tu = graph_.energy[p] * (0.5 * (vt + graph_.v[u]));
                const double* su = s_slab.data() + static_cast<std::size_t>(u) * sab;
                for (i64 col_i = 0; col_i < active_b; ++col_i) {
                  const double diff = st[col_i] - su[col_i];
                  cbn[static_cast<std::size_t>(col_i)] += w_tu * diff * diff;
                }
              }
            }
          }
        });
        den_s.assign(sab, 0.0);
        two_num_b.assign(sab, 0.0);
        for (i64 col_i = 0; col_i < active_b; ++col_i) {
          double ds = 0.0, tb = 0.0;
          for (i64 ch = 0; ch < chunks; ++ch) {
            ds += chunk_den[static_cast<std::size_t>(ch) * sab + static_cast<std::size_t>(col_i)];
            tb += chunk_b[static_cast<std::size_t>(ch) * sab + static_cast<std::size_t>(col_i)];
          }
          den_s[static_cast<std::size_t>(col_i)] = ds;
          two_num_b[static_cast<std::size_t>(col_i)] = tb / graph_.tot_d;
        }
      }

      std::vector<i64> work(sb, 0);
      for (i64 c = 0; c < b; ++c) {
        const i64 q = q0 + c;
        for (i64 p = start[q]; p < start[q + 1]; ++p) work[static_cast<std::size_t>(c)] += graph_.contacts(blocks[p]);
      }
      deal(work, kPerThread, threads, [&](i64 c, int slot, int team) {
        const i64 q = q0 + c;
        auto& pair = pair_[static_cast<std::size_t>(slot)];
        if (!pair) pair = std::make_unique<Pair>(graph_, device_.get());
        MouthContext ctx{};
        const i64 col_i = active_col[static_cast<std::size_t>(c)];
        if (col_i >= 0) {
          ctx.s_col = s_slab.data() + col_i;
          ctx.s_stride = active_b;
          ctx.den_s = den_s[static_cast<std::size_t>(col_i)];
          ctx.two_num_b = two_num_b[static_cast<std::size_t>(col_i)];
          ctx.mu_s = mu_s[static_cast<std::size_t>(c)];
          ctx.mass = mass_q[static_cast<std::size_t>(c)];
          ctx.has_dipole = true;
        }
        if (want_flux) ctx.out_flux = &per_query_flux[static_cast<std::size_t>(q)];
        const PairGeometry r = pair->mouth(blocks + start[q], start[q + 1] - start[q], conducts, team, &ctx);
        double* dst = out + out_stride * q;
        dst[0] = r.residual;
        dst[1] = r.conductance;
        dst[2] = r.perimeter;
        dst[3] = r.mass;
        if (out_stride >= 5) dst[4] = var_pi[static_cast<std::size_t>(c)];
      });
    }

    if (!want_flux) return 0;
    i64 total = 0;
    flux_ptr[0] = 0;
    for (i64 q = 0; q < count; ++q) {
      total += static_cast<i64>(per_query_flux[static_cast<std::size_t>(q)].size());
      flux_ptr[q + 1] = total;
    }
    if (total > room) return -1;
    for (i64 q = 0; q < count; ++q) {
      const i64 base = flux_ptr[q];
      const auto& row = per_query_flux[static_cast<std::size_t>(q)];
      for (std::size_t i = 0; i < row.size(); ++i) {
        flux_col[base + static_cast<i64>(i)] = row[i].first;
        flux_val[base + static_cast<i64>(i)] = row[i].second;
      }
    }
    return total;
  }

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
