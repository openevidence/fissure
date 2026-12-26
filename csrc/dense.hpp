// Dense binary64 algebra. Every output element adds its terms in row order with
// fused steps, so the bits are the same for every vector width, tile shape and
// number of threads.
#pragma once
#include "base.hpp"

namespace fissure {

// Rows and columns of one micro tile; its sums fill the registers.
#if defined(__AVX512F__)
constexpr i64 kStrip = 8, kVectors = 3;
#elif defined(__AVX2__)
constexpr i64 kStrip = 4, kVectors = 3;
#else
constexpr i64 kStrip = 4, kVectors = 4;
#endif
constexpr i64 kBlock = kVectors * kNative;
static_assert(kBlock % kStrip == 0);

namespace detail {
// c[r][:] += sum_h a[h][r] * b[h][:] for kStrip rows r of kBlock columns.
inline void tile(const double* a, const double* b, i64 depth, double* c, i64 stride) {
  vdouble s[kStrip][kVectors];
#pragma GCC unroll 8
  for (int r = 0; r < kStrip; ++r) {
#pragma GCC unroll 4
    for (int q = 0; q < kVectors; ++q) s[r][q] = *reinterpret_cast<const vdoubleu*>(c + r * stride + q * kNative);
  }
  for (i64 h = 0; h < depth; ++h) {
    vdouble v[kVectors];
#pragma GCC unroll 4
    for (int q = 0; q < kVectors; ++q) v[q] = *reinterpret_cast<const vdoubleu*>(b + h * kBlock + q * kNative);
#pragma GCC unroll 8
    for (int r = 0; r < kStrip; ++r) {
      const vdouble f = vsplat(a[h * kStrip + r]);
#pragma GCC unroll 4
      for (int q = 0; q < kVectors; ++q) s[r][q] = vfused(f, v[q], s[r][q]);
    }
  }
#pragma GCC unroll 8
  for (int r = 0; r < kStrip; ++r) {
#pragma GCC unroll 4
    for (int q = 0; q < kVectors; ++q) *reinterpret_cast<vdoubleu*>(c + r * stride + q * kNative) = s[r][q];
  }
}

// Columns [first, first + kBlock) of an m x d table, zero-padded.
inline void pack(const double* x, i64 m, i64 d, i64 first, double* out) {
  const i64 have = std::min(kBlock, d - first);
  for (i64 h = 0; h < m; ++h) {
    const double* row = x + h * d + first;
    for (i64 c = 0; c < have; ++c) out[h * kBlock + c] = row[c];
    for (i64 c = have; c < kBlock; ++c) out[h * kBlock + c] = 0.0;
  }
}

// Rows [first, first + kStrip) of an m x d table side by side, zero-padded.
inline void stand(const double* x, i64 m, i64 d, i64 first, double* out) {
  const i64 have = std::min(kStrip, m - first);
  for (i64 h = 0; h < d; ++h) {
    for (i64 r = 0; r < kStrip; ++r) out[h * kStrip + r] = r < have ? x[(first + r) * d + h] : 0.0;
  }
}
}  // namespace detail

inline i64 tile_rows(i64 d) { return std::max<i64>(64, std::min<i64>(4096, (i64{1} << 22) / (8 * std::max<i64>(1, d)))); }

// Sums of outer products. One job owns a strip of the upper triangle,
// and keeps every output element in a register while advancing through
// a row tile. This is the same sequence of binary64 FMAs as tile(),
// without making two additional packed copies of each row.
namespace detail {
template <int R, int C>
inline void scatter_tile(const double* a, i64 m, i64 d, double* out, i64 wide, i64 row, i64 col) {
  vdouble sums[R][C];
#pragma GCC unroll 8
  for (int r = 0; r < R; ++r) {
#pragma GCC unroll 4
    for (int c = 0; c < C; ++c) sums[r][c] = *reinterpret_cast<const vdoubleu*>(out + (row + r) * wide + col + c * kNative);
  }
  for (i64 t = 0; t < m; ++t, a += d) {
    vdouble right[C];
#pragma GCC unroll 4
    for (int c = 0; c < C; ++c) right[c] = *reinterpret_cast<const vdoubleu*>(a + col + c * kNative);
#pragma GCC unroll 8
    for (int r = 0; r < R; ++r) {
      const auto left = vsplat(a[row + r]);
#pragma GCC unroll 4
      for (int c = 0; c < C; ++c) sums[r][c] = vfused(left, right[c], sums[r][c]);
    }
  }
#pragma GCC unroll 8
  for (int r = 0; r < R; ++r) {
#pragma GCC unroll 4
    for (int c = 0; c < C; ++c) *reinterpret_cast<vdoubleu*>(out + (row + r) * wide + col + c * kNative) = sums[r][c];
  }
}
}  // namespace detail

template <class Load>
void add_scatter(i64 n, i64 d, Load&& load, double* s, int threads, i64 effort = 0) {
  // Even an entirely cached pool must mirror its upper triangle. The
  // rounded weighted outer products need not be symmetric bit for bit.
  if (!d) return;
  constexpr i64 strips = kStrip, vectors = 2, columns = vectors * kNative;
  static_assert(columns % strips == 0);
  const i64 wide = (d + columns - 1) / columns * columns;
  const i64 rows = std::min(n, 4 * tile_rows(d));
  // A final SIMD load may cross the end of a row; those lanes always
  // lie outside the requested columns and are never returned.
  Buffer<double> x(rows * d + columns), out(wide * wide);
  for (i64 i = 0; i < d; ++i) std::copy(s + i * d + i, s + i * d + d, out.data() + i * wide + i);
  std::vector<std::pair<i64, i64>> work;
  for (i64 i = 0; i < d; i += strips) {
    for (i64 j = i / columns * columns; j < d; j += columns) work.emplace_back(i, j);
  }
  for (i64 start = 0; start < n; start += rows) {
    const i64 m = std::min(n - start, rows);
    parallel_for(m, std::max<i64>(1, 65536 / std::max({i64{1}, d, effort})), threads,
                 [&](i64 a, i64 b, int) { load(start + a, start + b, x.data() + a * d); });
    const int team = threads_for(m * d * d / 2, 1 << 18, threads);
    Pool::instance().run(static_cast<i64>(work.size()), team, [&](i64 q, int) {
      const auto [i, j] = work[static_cast<std::size_t>(q)];
      detail::scatter_tile<strips, vectors>(x.data(), m, d, out.data(), wide, i, j);
    });
  }
  for (i64 i = 0; i < d; ++i)
    for (i64 j = i; j < d; ++j) s[i * d + j] = s[j * d + i] = out[i * wide + j];
}
// The right-hand factor of x (m x d) @ w (d x p), packed once for all callers.
class RightFactor {
 public:
  RightFactor(const double* w, i64 d, i64 p, int threads = 1) : d_(d), p_(p), blocks_((p + kBlock - 1) / kBlock), pack_(blocks_ * d * kBlock) {
    parallel_for(blocks_, 1, threads_for(d * p, i64{1} << 15, threads), [&](i64 a, i64 b, int) {
      for (i64 q = a; q < b; ++q) detail::pack(w, d_, p_, q * kBlock, pack_.data() + q * d_ * kBlock);
    });
  }
  // Right factor, expanded once when sending a metric to a device.
  void write(double* out) const {
    for (i64 h = 0; h < d_; ++h) {
      for (i64 j = 0; j < p_; ++j) out[h * p_ + j] = pack_[(j / kBlock * d_ + h) * kBlock + j % kBlock];
    }
  }
  void multiply(const double* x, i64 m, double* out) const {
    std::vector<double> strip(static_cast<std::size_t>(d_ * kStrip));
    for (i64 i = 0; i < m; i += kStrip) {
      detail::stand(x, m, d_, i, strip.data());
      for (i64 b = 0; b < blocks_; ++b) {
        double c[kStrip * kBlock] = {};
        detail::tile(strip.data(), pack_.data() + b * d_ * kBlock, d_, c, kBlock);
        const i64 width = std::min(kBlock, p_ - b * kBlock);
        for (i64 r = 0; r < std::min(kStrip, m - i); ++r) std::copy_n(c + r * kBlock, width, out + (i + r) * p_ + b * kBlock);
      }
    }
  }

 private:
  i64 d_, p_, blocks_;
  Buffer<double> pack_;
};

// Rows y (n x d) standing side by side, packed once: the right factor of x y'.
class RowFactor {
 public:
  template <class Load>  // load(begin, end, out) supplies rows
  RowFactor(i64 n, i64 d, Load&& load, int threads) : n_(n), d_(d), blocks_((n + kBlock - 1) / kBlock), pack_(blocks_ * d * kBlock) {
    parallel_for(blocks_, 1, threads_for(n * d, i64{1} << 15, threads), [&](i64 lo, i64 hi, int) {
      std::vector<double> y(static_cast<std::size_t>(kBlock * d));
      for (i64 b = lo; b < hi; ++b) {
        const i64 first = b * kBlock, have = std::min(kBlock, n_ - first);
        load(first, first + have, y.data());
        double* out = pack_.data() + b * d_ * kBlock;
        for (i64 h = 0; h < d_; ++h) {
          for (i64 c = 0; c < kBlock; ++c) out[h * kBlock + c] = c < have ? y[static_cast<std::size_t>(c * d_ + h)] : 0.0;
        }
      }
    });
  }
  // Products of m rows x with the first `columns` rows; returns the row length
  // of the result, `columns` rounded up to whole blocks but at most n.
  i64 multiply(const double* x, i64 m, double* out, i64 columns) const {
    const i64 blocks = (columns + kBlock - 1) / kBlock, wide = std::min(n_, blocks * kBlock);
    std::vector<double> strip(static_cast<std::size_t>(d_ * kStrip));
    for (i64 i = 0; i < m; i += kStrip) {
      detail::stand(x, m, d_, i, strip.data());
      for (i64 b = 0; b < blocks; ++b) {
        double c[kStrip * kBlock] = {};
        detail::tile(strip.data(), pack_.data() + b * d_ * kBlock, d_, c, kBlock);
        const i64 width = std::min(kBlock, wide - b * kBlock);
        for (i64 r = 0; r < std::min(kStrip, m - i); ++r) std::copy_n(c + r * kBlock, width, out + (i + r) * wide + b * kBlock);
      }
    }
    return wide;
  }

 private:
  i64 n_, d_, blocks_;
  Buffer<double> pack_;
};

inline void transpose(const double* a, i64 m, i64 n, double* out, int threads) {
  constexpr i64 kTile = 32;
  parallel_for(n, kTile, threads_for(m * n, i64{1} << 16, threads), [&](i64 lo, i64 hi, int) {
    for (i64 i0 = 0; i0 < m; i0 += kTile) {
      for (i64 j = lo; j < hi; ++j) {
        for (i64 i = i0; i < std::min(m, i0 + kTile); ++i) out[j * m + i] = a[i * n + j];
      }
    }
  });
}

// out (m x n) = x y' for rows x (m x d) and y (n x d).
inline void cross(const double* x, i64 m, const double* y, i64 n, i64 d, double* out, int threads) {
  const RowFactor right(n, d, [&](i64 a, i64 b, double* to) { std::copy(y + a * d, y + b * d, to); }, threads);
  parallel_for(m, kStrip * 4, threads_for(m * n * d, i64{1} << 18, threads), [&](i64 a, i64 b, int) { right.multiply(x + a * d, b - a, out + a * n, n); });
}

inline void product(const double* x, i64 m, i64 d, const double* w, i64 p, double* out, int threads) {
  const RightFactor right(w, d, p, threads);
  const i64 grain = std::max(kStrip, (i64{1} << 18) / std::max<i64>(1, d * p) / kStrip * kStrip);
  parallel_for(m, grain, threads, [&](i64 a, i64 b, int) { right.multiply(x + a * d, b - a, out + a * p); });
}

}  // namespace fissure
