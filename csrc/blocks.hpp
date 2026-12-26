// Blocks of rows: moments, a common metric, and the products of two blocks that
// a merge test needs. A block is a list of rows about their mean; it is read
// where the caller keeps it, or used through its d x d scatter matrix.
#pragma once
#include "rows.hpp"
#include "projection.hpp"

namespace fissure {

// The rows of a source in canonical order (null: as they stand), optionally on
// the axes that carry all of their variation.
struct Measure {
  const Source* source;
  const u32* order;
  i64 n;
  const double* axes;  // d x r, or null
  i64 r;
  BlockPages* pages;
  const void* turned;  // optional pre-packed RightFactor(axes, d, r)
  i64 dimension() const { return axes ? r : source->d; }
};

// Rows of a measure as they are needed: on its axes, or in the columns of the
// matrix. Inner products are the same in both, and there no row is turned.
class Loader {
 public:
  Loader(const Measure& m, int threads, bool turned = true) : m_(m) {
    if (m.pages && m.pages->projected) {
      shape_ = *m.source;
      shape_.d = m.r;
      m_.source = &shape_;
      m_.axes = nullptr;
    }
    if (m_.axes && turned) {
      if (m_.turned) factor_ = static_cast<const RightFactor*>(m_.turned);
      else {
        own_factor_ = std::make_unique<RightFactor>(m.axes, m.source->d, m.r, threads);
        factor_ = own_factor_.get();
      }
    }
  }
  // Rows on the axes, given by their canonical positions (null: from `first` on).
  void operator()(const u32* position, i64 first, i64 count, double* out) const {
    if (!m_.axes) return raw(position, first, count, out);
    std::vector<double> x(static_cast<std::size_t>(std::min(count, kBatch) * columns()));
    for (i64 a = 0; a < count; a += kBatch) {
      const i64 have = std::min(kBatch, count - a);
      raw(position ? position + a : nullptr, first + a, have, x.data());
      factor_->multiply(x.data(), have, out + a * m_.r);
    }
  }
  // The same about a centre.
  void centred(const u32* position, i64 count, const double* center, double* out) const {
    (*this)(position, 0, count, out);
    shift(count, m_.dimension(), center, out);
  }
  i64 columns() const { return m_.source->d; }
  // Rows in the columns of the matrix, about a centre given there.
  void plain(const u32* position, i64 count, const double* center, double* out) const {
    raw(position, 0, count, out);
    shift(count, columns(), center, out);
  }
  // Vectors v (q x r) on the axes in the columns of the matrix (q x d).
  const double* lift(const double* v, i64 q, Buffer<double>& room, int threads) const {
    if (!m_.axes) return v;
    const i64 d = columns(), r = m_.r;
    room.reset(q * d);
    parallel_for(d, 64, threads_for(q * d * r, i64{1} << 17, threads), [&](i64 lo, i64 hi, int) {
      for (i64 h = lo; h < hi; ++h) {
        for (i64 e = 0; e < q; ++e) room[e * d + h] = dot(m_.axes + h * r, v + e * r, r);
      }
    });
    return room.data();
  }
  // And back.
  void lower(const double* y, i64 q, double* out, int threads) const {
    const i64 d = columns(), r = m_.r;
    if (!m_.axes) {
      std::copy_n(y, q * d, out);
      return;
    }
    parallel_for(r, 256, threads_for(q * d * r, i64{1} << 17, threads), [&](i64 lo, i64 hi, int) {
      for (i64 e = 0; e < q; ++e) {
        std::fill(out + e * r + lo, out + e * r + hi, 0.0);
        for (i64 h = 0; h < d; ++h) {
          const double* axis = m_.axes + h * r;
          for (i64 c = lo; c < hi; ++c) out[e * r + c] += y[e * d + h] * axis[c];
        }
      }
    });
  }

 private:
  void raw(const u32* position, i64 first, i64 count, double* out) const {
    if (m_.pages) return m_.pages->read(position, first, count, out);
    i64 at[kBatch];
    for (i64 a = 0; a < count; a += kBatch) {
      const i64 have = std::min(kBatch, count - a);
      for (i64 t = 0; t < have; ++t) at[t] = position ? static_cast<i64>(position[a + t]) : first + a + t;
      follow(m_.order, at, have);
      load_batch(*m_.source, at, have, out + a * columns());
    }
  }
  static void shift(i64 count, i64 d, const double* center, double* out) {
    for (i64 t = 0; t < count; ++t) {
      for (i64 h = 0; h < d; ++h) out[t * d + h] -= center[h];
    }
  }
  Source shape_{};
  Measure m_;
  const RightFactor* factor_ = nullptr;
  std::unique_ptr<RightFactor> own_factor_;
};

// Canonical positions of the members of each block. `order` lists input rows,
// owner gives the site of an input row and label the block of a site.
struct Blocks {
  Buffer<i64> start;
  Buffer<u32> item;
  Blocks(const u32* order, i64 n, const u16* owner, const i32* label, i64 k) : start(k + 1), item(n) {
    for (i64 t = 0; t < n; ++t) ++start[label[owner[order[t]]] + 1];
    for (i64 b = 0; b < k; ++b) start[b + 1] += start[b];
    Buffer<i64> at(k);
    std::copy_n(start.data(), k, at.data());
    for (i64 t = 0; t < n; ++t) item[at[label[owner[order[t]]]]++] = static_cast<u32>(t);
  }
};

// Mean, trace of the scatter and third radial moment of every block, and the
// scatter matrix itself for the blocks that ask for one.
inline void block_moments(const Measure& m, const Blocks& blocks, i64 k, double* mean, double* radial, double* trace,
                          double* const* scatter, int threads) {
  const Loader load(m, threads);
  const i64 r = m.dimension(), d = load.columns();
  constexpr i64 kPiece = RawBlocks::kMoment;
  std::vector<i64> order(static_cast<std::size_t>(k));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](i64 a, i64 b) { return blocks.start[a + 1] - blocks.start[a] > blocks.start[b + 1] - blocks.start[b]; });
  Pool::instance().run(k, threads, [&](i64 q, int) {
    const i64 b = order[static_cast<std::size_t>(q)];
    const u32* item = blocks.item.data() + blocks.start[b];
    const i64 count = blocks.start[b + 1] - blocks.start[b];
    const i64 pieces = (count + kPiece - 1) / kPiece;
    const std::size_t width = static_cast<std::size_t>(d);
    std::vector<double> sums(static_cast<std::size_t>(pieces) * width, 0.0), centre(width, 0.0), out(width, 0.0);
    parallel_for(count, kPiece, threads, [&](i64 lo, i64 hi, int) {
      std::vector<double> x(static_cast<std::size_t>(std::min<i64>(hi - lo, 64)) * width);
      double* s = sums.data() + (lo / kPiece) * d;
      for (i64 a = lo; a < hi; a += 64) {
        const i64 have = std::min<i64>(64, hi - a);
        load.plain(item + a, have, centre.data(), x.data());
        for (i64 t = 0; t < have; ++t) {
          for (i64 h = 0; h < d; ++h) s[h] += x[static_cast<std::size_t>(t * d + h)];
        }
      }
    });
    for (i64 p = 0; p < pieces; ++p) {
      for (std::size_t h = 0; h < width; ++h) centre[h] += sums[static_cast<std::size_t>(p) * width + h];
    }
    for (double& c : centre) c /= static_cast<double>(count);
    load.lower(centre.data(), 1, mean + b * r, threads);
    // sum (|x|^2 - mean |x|^2) x over centred rows, from three partial sums.
    std::vector<double> third(static_cast<std::size_t>(pieces) * width, 0.0), level(static_cast<std::size_t>(pieces), 0.0);
    std::fill(sums.begin(), sums.end(), 0.0);
    parallel_for(count, kPiece, threads, [&](i64 lo, i64 hi, int) {
      std::vector<double> x(static_cast<std::size_t>(std::min<i64>(hi - lo, 64)) * width);
      const i64 p = lo / kPiece;
      double *s = sums.data() + p * d, *c = third.data() + p * d;
      for (i64 a = lo; a < hi; a += 64) {
        const i64 have = std::min<i64>(64, hi - a);
        load.plain(item + a, have, centre.data(), x.data());
        for (i64 t = 0; t < have; ++t) {
          const double* row = x.data() + t * d;
          const double r2 = squared_norm(row, d);
          level[static_cast<std::size_t>(p)] += r2;
          for (i64 h = 0; h < d; ++h) {
            s[h] += row[h];
            c[h] += r2 * row[h];
          }
        }
      }
    });
    double total = 0.0;
    for (double v : level) total += v;
    trace[b] = total;
    const double typical = total / static_cast<double>(count);
    for (std::size_t p = 0; p < static_cast<std::size_t>(pieces); ++p) {
      for (std::size_t h = 0; h < width; ++h) out[h] += third[p * width + h] - typical * sums[p * width + h];
    }
    load.lower(out.data(), 1, radial + b * r, threads);
    if (scatter[b]) {
      std::fill(scatter[b], scatter[b] + r * r, 0.0);
      add_scatter(count, r, [&](i64 lo, i64 hi, double* x) { load.centred(item + lo, hi - lo, mean + b * r, x); }, scatter[b], threads);
    }
  });
}

// Metric of the blocks: along each common axis of the pooled scatter W and of
// the centres C, the variance is one row's share of W plus that of the centres,
//   A = W / n + C' C / (k - 1).
// Rows are divided by the root of W first. There the centres span r directions
// v_i with singular values s_i, and the root of A^-1 is
//   sqrt(n) I + sum_i (1 / sqrt(1 / n + s_i^2 / (k - 1)) - sqrt(n)) v_i v_i'.
// Factoring A itself would square the ratio of the two scales.
class Metric {
 public:
  Metric(const double* pooled, i64 d, const double* centres, i64 k, double n, int threads) : d_(d), root_(std::sqrt(n)), factor_(pooled, d, threads) {
    if (!factor_.valid()) return;
    Buffer<double> z(k * d), u(k * std::min(k, d)), v(std::min(k, d) * d);
    std::copy_n(centres, k * d, z.data());
    factor_.solve(z.data(), k);
    std::vector<double> s(static_cast<std::size_t>(std::min(k, d)));
    r_ = thin_svd(z.data(), k, d, u.data(), s.data(), v.data(), threads);
    free_ = static_cast<double>(d - r_);
    for (i64 i = 0; i < r_; ++i) free_ += 1.0 / (1.0 + s[static_cast<std::size_t>(i)] * s[static_cast<std::size_t>(i)]);
    if (!r_) return;
    Buffer<double> upright(d * r_);
    for (i64 i = 0; i < r_; ++i) {
      const double own = s[static_cast<std::size_t>(i)] / std::sqrt(std::max(1.0, static_cast<double>(k - 1)));
      const double change = 1.0 / std::hypot(1.0 / root_, own) - root_;
      for (i64 h = 0; h < d; ++h) {
        upright[h * r_ + i] = v[i * d + h];
        v[i * d + h] *= change;
      }
    }
    along_ = std::make_unique<RightFactor>(upright.data(), d, r_);
    back_ = std::make_unique<RightFactor>(v.data(), r_, d);
  }
  bool valid() const { return factor_.valid(); }
  i64 stored() const { return factor_.width() * factor_.width() + 2 * d_ * r_; }
  void write(double* out, i32& rank, double& scale) const {
    rank = static_cast<i32>(r_);
    scale = root_;
    factor_.write(out);
    out += factor_.width() * factor_.width();
    if (r_) {
      along_->write(out);
      back_->write(out + d_ * r_);
    }
  }
  // Dimensions left to the spread once the centres have claimed theirs.
  double free_dimension() const { return free_; }

  void apply(double* x, i64 m, int threads) const {
    const i64 grain = std::max<i64>(kStrip, (i64{1} << 18) / (d_ * d_) / kStrip * kStrip);
    parallel_for(m, grain, threads, [&](i64 a, i64 b, int) { apply(x + a * d_, b - a); });
  }

  // Turn m rows into rows y with |y|^2 = x A^-1 x'.
  void apply(double* x, i64 m) const {
    factor_.solve(x, m);
    std::vector<double> t(static_cast<std::size_t>(m * r_)), y(static_cast<std::size_t>(r_ ? m * d_ : 0));
    if (r_) {
      along_->multiply(x, m, t.data());
      back_->multiply(t.data(), m, y.data());
    }
    for (i64 e = 0; e < m * d_; ++e) x[e] = root_ * x[e] + (r_ ? y[static_cast<std::size_t>(e)] : 0.0);
  }

 private:
  i64 d_, r_ = 0;
  double root_, free_ = 0.0;
  Factor factor_;
  std::unique_ptr<RightFactor> along_, back_;
};

// Sums of q = |x - mean_b|^2 in a metric and of q^2 over each block.
inline void whitened_moments(const Measure& m, const Blocks& blocks, i64 k, const double* mean, const Metric& metric,
                             double* second, double* fourth, int threads) {
  const i64 d = m.dimension();
  const Loader load(m, threads);
  constexpr i64 kPiece = 256;
  struct Piece {
    i64 block, lo, hi;
  };
  std::vector<Piece> pieces;
  for (i64 b = 0; b < k; ++b) {
    if (blocks.start[b + 1] - blocks.start[b] <= 1) continue;
    for (i64 t = blocks.start[b]; t < blocks.start[b + 1]; t += kPiece) pieces.push_back({b, t, std::min(blocks.start[b + 1], t + kPiece)});
  }
  std::vector<double> two(pieces.size()), four(pieces.size());
  Pool::instance().run(static_cast<i64>(pieces.size()), threads, [&](i64 q, int) {
    const Piece& e = pieces[static_cast<std::size_t>(q)];
    const i64 count = e.hi - e.lo;
    std::vector<double> x(static_cast<std::size_t>(count * d));
    load.centred(blocks.item.data() + e.lo, count, mean + e.block * d, x.data());
    metric.apply(x.data(), count);
    double a = 0.0, b = 0.0;
    for (i64 t = 0; t < count; ++t) {
      const double r2 = squared_norm(x.data() + t * d, d);
      a += r2;
      b += r2 * r2;
    }
    two[static_cast<std::size_t>(q)] = a;
    four[static_cast<std::size_t>(q)] = b;
  });
  std::fill(second, second + k, 0.0);
  std::fill(fourth, fourth + k, 0.0);
  for (std::size_t q = 0; q < pieces.size(); ++q) {
    second[pieces[q].block] += two[q];
    fourth[pieces[q].block] += four[q];
  }
}

struct Block {
  const u32* rows;      // canonical positions
  i64 count;
  const double* mean;
  const double* dense;  // scatter matrix, or null
  const void* dense_factor;  // optional pre-packed RightFactor(dense, d, d)
};

// Scatter matrix of a block.
inline void block_scatter(const Loader& load, const Block& b, i64 d, double* out, int threads) {
  if (b.dense) {
    std::copy_n(b.dense, d * d, out);
    return;
  }
  std::fill(out, out + d * d, 0.0);
  add_scatter(b.count, d, [&](i64 lo, i64 hi, double* x) { load.centred(b.rows + lo, hi - lo, b.mean, x); }, out, threads);
}

// Sum of the scatter matrices of several blocks: each about its own mean, or
// all of them about a common one.
inline void sum_scatter(const Loader& load, const Block* block, i64 k, i64 d, const double* mean, double* out, int threads) {
  std::fill(out, out + d * d, 0.0);
  std::vector<double> step(static_cast<std::size_t>(d));
  std::vector<const Block*> open;  // without a matrix: from their rows
  std::vector<i64> start{0};
  for (i64 b = 0; b < k; ++b) {
    if (!block[b].dense) {
      open.push_back(block + b);
      start.push_back(start.back() + block[b].count);
      continue;
    }
    if (mean) {
      for (i64 h = 0; h < d; ++h) step[static_cast<std::size_t>(h)] = block[b].mean[h] - mean[h];
    }
    parallel_for(d, std::max<i64>(1, (i64{1} << 16) / d), threads, [&](i64 lo, i64 hi, int) {
      for (i64 i = lo; i < hi; ++i) {
        const double f = static_cast<double>(block[b].count) * step[static_cast<std::size_t>(i)];
        for (i64 j = 0; j < d; ++j) out[i * d + j] += block[b].dense[i * d + j] + f * step[static_cast<std::size_t>(j)];
      }
    });
  }
  add_scatter(start.back(), d, [&](i64 a, i64 b, double* x) {
    std::size_t q = static_cast<std::size_t>(std::upper_bound(start.begin(), start.end(), a) - start.begin()) - 1;
    for (i64 t = a; t < b; ++q) {
      const i64 end = std::min(b, start[q + 1]);
      load.centred(open[q]->rows + (t - start[q]), end - t, mean ? mean : open[q]->mean, x + (t - a) * d);
      t = end;
    }
  }, out, threads);
}

// Log ratio of the observed concentration of q over a block to that of a
// Gaussian with the same scatter.
inline void concentration(const Loader& load, const Block* block, i64 k, i64 d, const Metric& metric, const double* second,
                          const double* fourth, double* log_ratio, double* variance, int threads) {
  // A large block needs two matrices: as many at once as fit into a tile.
  const int team = static_cast<int>(std::max<i64>(1, std::min<i64>(threads, (i64{1} << 25) / (16 * d * d))));
  Pool::instance().run(k, team, [&](i64 b, int) {
    log_ratio[b] = 0.0;
    if (variance) variance[b] = 0.0;
    const Block& own = block[b];
    if (own.count <= 1 || second[b] == 0.0) return;
    // The whitened scatter, or the Gram matrix of whitened rows, which has
    // the same non-zero spectrum.
    const bool wide = own.count < d;
    const i64 side = wide ? own.count : d;
    Buffer<double> g(side * side);
    {
      Buffer<double> x(side * d);
      if (wide) {
        load.centred(own.rows, side, own.mean, x.data());
        metric.apply(x.data(), side, threads);
        cross(x.data(), side, x.data(), side, d, g.data(), threads);
      } else {
        if (own.dense) std::copy(own.dense, own.dense + d * d, x.data());
        else block_scatter(load, own, d, x.data(), threads);
        metric.apply(x.data(), d, threads);
        transpose(x.data(), d, d, g.data(), threads);
        metric.apply(g.data(), d, threads);
      }
    }
    double tr_g = 0.0;
    for (i64 i = 0; i < side; ++i) tr_g += g[i * side + i];
    if (tr_g == 0.0) return;
    for (double& v : g) v /= second[b];
    const double n = static_cast<double>(own.count), t2 = squared_norm(g.data(), side * side);
    const double expected = (1.0 + 2.0 * t2) * (n - 1.0) / (n + 1.0);
    log_ratio[b] = std::log(n * fourth[b] / (second[b] * second[b]) / expected);
    const double f = n - 1.0;
    if (!variance || f <= 2.0) return;
    // Take off the mean 1 / f on the f dimensions. Rows leave their common
    // mean out; a d x d scatter leaves f - d of the dimensions empty.
    for (i64 i = 0; i < side; ++i) {
      g[i * side + i] -= 1.0 / f;
      if (!wide) continue;
      for (i64 j = 0; j < side; ++j) g[i * side + j] += 1.0 / (f * n);
    }
    const double empty = wide ? 0.0 : f - static_cast<double>(d);
    // tr E^4 = |E E'|^2, one symmetric product.
    Buffer<double> square(side * side);
    add_scatter(side, side, [&](i64 lo, i64 hi, double* out) { std::copy(g.data() + lo * side, g.data() + hi * side, out); }, square.data(), threads);
    const double u = squared_norm(g.data(), side * side) + empty / (f * f);
    const double v = squared_norm(square.data(), side * side) + empty / (f * f * f * f);
    const double numerator = std::max(0.0, (f * f + 6.0 * f + 12.0) * u * u + 2.0 * f * (f + 2.0) * v);
    variance[b] = 8.0 * (f - 2.0) * numerator / ((f + 2.0) * (f + 2.0) * (f + 4.0) * (f + 6.0)) / (expected * expected);
  });
}

// out = v S for q vectors v (q x d).
inline void act(const Loader& load, const Block& b, const double* v, i64 q, i64 d, double* out, int threads) {
  if (b.dense) return product(v, q, d, b.dense, d, out, threads);
  constexpr i64 kPiece = 64;
  const i64 pieces = (b.count + kPiece - 1) / kPiece;
  Buffer<double> lifted, middle;
  v = load.lift(v, q, lifted, threads);
  const double* mean = load.lift(b.mean, 1, middle, threads);
  d = load.columns();
  Buffer<double> part(pieces * q * d), sum(q * d);
  parallel_for(b.count, kPiece, threads_for(b.count * d * (q + 1), i64{1} << 16, threads), [&](i64 lo, i64 hi, int) {
    std::vector<double> z(static_cast<std::size_t>((hi - lo) * d));
    load.plain(b.rows + lo, hi - lo, mean, z.data());
    double* own = part.data() + lo / kPiece * q * d;
    for (i64 t = 0; t < hi - lo; ++t) {
      const double* row = z.data() + t * d;
      for (i64 e = 0; e < q; ++e) {
        const double along = dot(row, v + e * d, d);
        double* y = own + e * d;
        for (i64 h = 0; h < d; ++h) y[h] += along * row[h];
      }
    }
  });
  for (i64 p = 0; p < pieces; ++p) {
    for (i64 e = 0; e < q * d; ++e) sum[e] += part[p * q * d + e];
  }
  load.lower(sum.data(), q, out, threads);
}

// Largest eigenvalue of the scatter matrix of a block: Lanczos steps, each
// orthogonal to all before, until what is left over of the best direction,
// squared, is lost in rounding. The value is missed by less than this
// remainder squared over the distance to the next one.
inline double longest(const Loader& load, const Block& b, i64 d, int threads) {
  std::vector<double> basis, diagonal, off, value, rest, last, next(static_cast<std::size_t>(d));
  // A fixed direction without symmetry: multiples of the golden section.
  for (i64 h = 0; h < d; ++h) next[static_cast<std::size_t>(h)] = std::fmod(static_cast<double>(h + 1) * 0.6180339887498949, 1.0) - 0.5;
  double norm = std::sqrt(squared_norm(next.data(), d)), best = 0.0;
  for (i64 k = 0; k < d; ++k) {
    basis.resize(static_cast<std::size_t>((k + 1) * d));
    double* q = basis.data() + k * d;
    for (i64 h = 0; h < d; ++h) q[h] = next[static_cast<std::size_t>(h)] / norm;
    act(load, b, q, 1, d, next.data(), threads);
    diagonal.push_back(dot(q, next.data(), d));
    for (int pass = 0; pass < 2; ++pass) {
      for (i64 j = 0; j <= k; ++j) {
        const double* old = basis.data() + j * d;
        const double along = dot(old, next.data(), d);
        for (i64 h = 0; h < d; ++h) next[static_cast<std::size_t>(h)] -= along * old[h];
      }
    }
    norm = std::sqrt(squared_norm(next.data(), d));
    off.push_back(norm);
    value = diagonal;
    rest = off;
    last.assign(value.size(), 0.0);
    last.back() = 1.0;
    detail::implicit_ql(value.data(), rest.data(), k + 1, [&](i64 i, double c, double s) {
      double &x = last[static_cast<std::size_t>(i)], &y = last[static_cast<std::size_t>(i + 1)];
      const double f = y;
      y = s * x + c * f;
      x = c * x - s * f;
    });
    const std::size_t top = static_cast<std::size_t>(std::max_element(value.begin(), value.end()) - value.begin());
    best = value[top];
    const double remainder = norm * last[top];
    if (remainder * remainder <= kEps * best * best) break;
  }
  return best;
}


// Inner product of the scatter matrices of two blocks. Between rows it is the
// sum of all squared products of a row of one with a row of the other.
inline double inner(const Loader& load, const Block& a, const Block& b, i64 d, int threads) {
  if (a.dense && b.dense) {
    return parallel_sum(d * d, i64{1} << 15, threads, [&](i64 lo, i64 hi) { return dot(a.dense + lo, b.dense + lo, hi - lo); });
  }
  if (a.dense) return inner(load, b, a, d, threads);
  if (b.dense) {  // sum of z S z'
    std::unique_ptr<RightFactor> own_right;
    const RightFactor* right_ptr = static_cast<const RightFactor*>(b.dense_factor);
    if (!right_ptr) {
      own_right = std::make_unique<RightFactor>(b.dense, d, d, threads);
      right_ptr = own_right.get();
    }
    const i64 chunk = std::max<i64>(1, std::min<i64>(64, (i64{1} << 12) / std::max<i64>(1, d)));
    return parallel_sum(a.count, chunk, threads_for(a.count * d * d, i64{1} << 18, threads), [&](i64 lo, i64 hi) {
      Buffer<double> z((hi - lo) * d), y((hi - lo) * d);
      load.centred(a.rows + lo, hi - lo, a.mean, z.data());
      right_ptr->multiply(z.data(), hi - lo, y.data());
      return dot(z.data(), y.data(), (hi - lo) * d);
    });
  }
  if (a.count < b.count) return inner(load, b, a, d, threads);
  // Of a table with itself only the part up to the diagonal is formed.
  const bool same = a.rows == b.rows;
  Buffer<double> first, second;
  const double *here = load.lift(a.mean, 1, first, threads), *there = load.lift(b.mean, 1, second, threads);
  d = load.columns();
  const RowFactor right(b.count, d, [&](i64 lo, i64 hi, double* x) { load.plain(b.rows + lo, hi - lo, there, x); }, threads);
  return parallel_sum(a.count, 64, threads_for(a.count * b.count * d, i64{1} << 18, threads), [&](i64 lo, i64 hi) {
    Buffer<double> z((hi - lo) * d), y((hi - lo) * b.count);
    load.plain(a.rows + lo, hi - lo, here, z.data());
    const i64 width = right.multiply(z.data(), hi - lo, y.data(), same ? hi : b.count);
    double sum = 0.0;
    for (i64 i = lo; i < hi; ++i) {
      const double* row = y.data() + (i - lo) * width;
      sum += same ? 2.0 * squared_norm(row, i) + row[i] * row[i] : squared_norm(row, width);
    }
    return sum;
  });
}

// v' S v for q vectors v (q x d), from the rows.
inline void forms(const Loader& load, const Block& b, const double* v, i64 q, i64 d, double* out, int threads) {
  constexpr i64 kPiece = RawBlocks::kForm;
  Buffer<double> lifted, middle;
  v = load.lift(v, q, lifted, threads);
  const double* mean = load.lift(b.mean, 1, middle, threads);
  d = load.columns();
  const RowFactor right(q, d, [&](i64 lo, i64 hi, double* x) { std::copy(v + lo * d, v + hi * d, x); }, threads);
  const i64 pieces = (b.count + kPiece - 1) / kPiece;
  Buffer<double> part(pieces * q);
  parallel_for(b.count, kPiece, threads_for(b.count * d * (q + 1), i64{1} << 16, threads), [&](i64 lo, i64 hi, int) {
    Buffer<double> z((hi - lo) * d), y((hi - lo) * q);
    load.plain(b.rows + lo, hi - lo, mean, z.data());
    right.multiply(z.data(), hi - lo, y.data(), q);
    double* own = part.data() + lo / kPiece * q;
    for (i64 t = 0; t < hi - lo; ++t) {
      for (i64 e = 0; e < q; ++e) own[e] += y[t * q + e] * y[t * q + e];
    }
  });
  std::fill(out, out + q, 0.0);
  for (i64 p = 0; p < pieces; ++p) {
    for (i64 e = 0; e < q; ++e) out[e] += part[p * q + e];
  }
}

// ------------------------------------------------------------ along a line
namespace detail {

using Wide = unsigned __int128;

// Whole numbers fall into 2^kFine bins for every doubling of their size, on
// either side of zero; bins ascend with the numbers.
constexpr int kFine = 8;
constexpr i64 kHalf = (62 - kFine + 1) << kFine;  // numbers stay below 2^62
inline i64 rung(i64 q) {
  const u64 size = q < 0 ? -static_cast<u64>(q) : static_cast<u64>(q);
  const int shift = std::max(0, 63 - kFine - std::countl_zero(size | 1));
  const i64 at = (static_cast<i64>(shift) << kFine) + static_cast<i64>(size >> shift);
  return q < 0 ? kHalf - at : kHalf + at;
}
// Largest number of a bin less the smallest.
inline double rung_width(i64 bin) {
  const i64 shift = std::max<i64>(0, (std::abs(bin - kHalf) >> kFine) - 1);
  return std::ldexp(1.0, static_cast<int>(shift)) - 1.0;
}

struct Sums {
  i64 count = 0, sum = 0;
  Wide square = 0;
  void add(i64 q) {
    ++count;
    sum += q;
    square += static_cast<Wide>(static_cast<__int128>(q) * q);
  }
  void add(const Sums& o) {
    count += o.count;
    sum += o.sum;
    square += o.square;
  }
  Sums rest(const Sums& all) const { return {all.count - count, all.sum - sum, all.square - square}; }
  double mean() const { return static_cast<double>(sum) / static_cast<double>(count); }
  double variance() const {  // exact up to the last division
    const Wide own = static_cast<Wide>(static_cast<__int128>(sum) * sum);
    return static_cast<double>(square * static_cast<Wide>(count) - own) / (static_cast<double>(count) * static_cast<double>(count));
  }
};

// Reduction of the variance by a cut above the rows of `below`, per row.
struct Gain {
  double n, mean;
  double fall(const Sums& below) const { return static_cast<double>(below.count) * mean - static_cast<double>(below.sum); }
  double at(double fall, double k) const { return fall * fall / (k * (n - k)); }
  double operator()(const Sums& below) const { return at(fall(below), static_cast<double>(below.count)); }
  // Bound for all cuts inside a bin of rows: between its edges the fall lies
  // above its chord, by at most a quarter of rows times width.
  double bound(const Sums& below, const Sums& bin, double width) const {
    const double k0 = static_cast<double>(below.count), m = static_cast<double>(bin.count);
    const double first = fall(below), slope = mean - bin.mean(), lift = 0.25 * m * width;
    const auto chord = [&](double k) { return at(std::fabs(first + slope * (k - k0)) + lift, k); };
    const double lo = std::max(1.0, k0), hi = std::min(n - 1.0, k0 + m);
    double most = std::max(chord(lo), chord(hi));
    const double base = first - slope * k0 + lift, still = base * n / (slope * n + 2.0 * base);
    if (still > lo && still < hi) most = std::max(most, chord(still));
    return most * (1.0 + 1e-9);
  }
};

}  // namespace detail

// The rows of two blocks along a direction v. out[0..3]: cut in two where the
// variance within both parts is least, the rows below the cut, the squared
// distance of the two means and the variance of either part; no rows below when
// all are one point. out[4..5]: sum of the cubed deviations from the mean of
// each block. `within` bounds the sum of the squared deviations.
//
// Positions become whole numbers, so that sums are exact and free of order.
// Many rows are counted into bins first; only bins that may hold the best cut
// are looked into.
constexpr i64 kSorted = i64{1} << 17;
inline void line(const Loader& load, const Block& a, const Block& b, const double* v, i64 d, double within, double* out, int threads,
                 Projection* cache = nullptr, const i32* groups = nullptr, int ranges = 0) {
  using namespace detail;
  constexpr i64 kPiece = 256;
  const i64 n = a.count + b.count;
  std::fill(out, out + 6, 0.0);
  double apart = 0.0;
  for (i64 h = 0; h < d; ++h) apart += (b.mean[h] - a.mean[h]) * v[h];
  const double share = static_cast<double>(b.count) / static_cast<double>(n);
  const double shift[2] = {-share * apart, (1.0 - share) * apart};  // means of the blocks from the common one
  const double energy = within + static_cast<double>(a.count) * share * apart * apart;
  if (!(energy > 0.0)) return;
  // Deviations add up to at most sqrt(n * energy): below 2^61 in these units.
  Buffer<double> lifted, middle[2];
  v = load.lift(v, 1, lifted, threads);
  const double* mean[2] = {load.lift(a.mean, 1, middle[0], threads), load.lift(b.mean, 1, middle[1], threads)};
  d = load.columns();
  const double units = std::ldexp(1.0, std::min(1000, 60 - std::ilogb(std::sqrt(static_cast<double>(n) * energy))));
  const auto whole = [&](double t) { return static_cast<i64>(std::llrint(std::clamp(t * units, -0x1p61, 0x1p61))); };

  const bool sorted = n <= kSorted;
  Buffer<u64> key(sorted ? n : 0);
  if (sorted) cache = nullptr;
  Buffer<u16> bin(sorted || cache ? 0 : n);
  std::vector<Buffer<Sums>> own(static_cast<std::size_t>(threads));
  constexpr u64 kSign = u64{1} << 63;
  i64 first = 0;
  Buffer<Sums> table(sorted ? 0 : 2 * kHalf);
  if (cache) {
    cache->project(groups, ranges, a.count, b.count, v, mean, shift, units, table.data(), out);
  } else {
    for (const Block* one : {&a, &b}) {
      const double from = shift[first > 0];
      out[4 + (first > 0)] = 0.0;
      std::vector<double> cube(static_cast<std::size_t>((one->count + kPiece - 1) / kPiece), 0.0);
      parallel_for(one->count, kPiece, threads_for(one->count * d, i64{1} << 16, threads), [&, first](i64 lo, i64 hi, int slot) {
        std::vector<double> z(static_cast<std::size_t>((hi - lo) * d));
        load.plain(one->rows + lo, hi - lo, mean[first > 0], z.data());
        Buffer<Sums>& table = own[static_cast<std::size_t>(slot)];
        if (!sorted && !table.size()) table.reset(2 * kHalf);
        double third = 0.0;
        for (i64 t = lo; t < hi; ++t) {
          const double u = dot(z.data() + (t - lo) * d, v, d);
          third += u * u * u;
          const i64 q = whole(u + from);
          if (sorted) {
            key[first + t] = static_cast<u64>(q) ^ kSign;
          } else {
            const i64 at = rung(q);
            bin[first + t] = static_cast<u16>(at);
            table[at].add(q);
          }
        }
        cube[static_cast<std::size_t>(lo / kPiece)] = third;
      });
      for (double c : cube) out[4 + (first > 0)] += c;
      first += one->count;
    }
  }
  Sums all;
  for (const auto& t : own) {
    for (i64 q = 0; q < t.size(); ++q) table[q].add(t[q]);
  }
  own.clear();
  for (i64 q = 0; q < table.size(); ++q) all.add(table[q]);
  for (i64 t = 0; t < key.size(); ++t) all.add(static_cast<i64>(key[t] ^ kSign));
  const Gain gain{static_cast<double>(n), all.mean()};

  std::vector<u8> open(static_cast<std::size_t>(table.size()), 0);
  if (!sorted) {
    double best = 0.0;
    Sums below;
    for (i64 q = 0; q < table.size(); ++q) {
      if (!table[q].count) continue;
      if (below.count) best = std::max(best, gain(below));
      below.add(table[q]);
    }
    below = Sums{};
    for (i64 q = 0; q < table.size(); ++q) {
      if (!table[q].count) continue;
      open[static_cast<std::size_t>(q)] = table[q].count > 1 && rung_width(q) > 0.0 && gain.bound(below, table[q], rung_width(q)) > best;
      below.add(table[q]);
    }
    if (cache) {
      i64 count = 0;
      for (i64 q = 0; q < table.size(); ++q)
        if (open[q]) count += table[q].count;
      key.reset(count);
      cache->fetch(n, open.data(), key);
    } else {
      std::vector<std::vector<u64>> found(static_cast<std::size_t>(threads));
      first = 0;
      for (const Block* one : {&a, &b}) {
        parallel_for(one->count, 16 * kPiece, threads, [&, first](i64 lo, i64 hi, int slot) {
          std::vector<u32> row;
          for (i64 t = lo; t < hi; ++t) {
            if (open[bin[first + t]]) row.push_back(one->rows[t]);
          }
          std::vector<double> z(row.size() * static_cast<std::size_t>(d));
          load.plain(row.data(), static_cast<i64>(row.size()), mean[first > 0], z.data());
          for (std::size_t t = 0; t < row.size(); ++t)
            found[static_cast<std::size_t>(slot)].push_back(
                static_cast<u64>(whole(dot(z.data() + static_cast<i64>(t) * d, v, d) + shift[first > 0])) ^ kSign);
        });
        first += one->count;
      }
      i64 total = 0;
      for (const auto& f : found) total += static_cast<i64>(f.size());
      key.reset(total);
      total = 0;
      for (const auto& f : found) total = std::copy(f.begin(), f.end(), key.data() + total) - key.data();
    }
  }
  if (key.size()) radix_sort(key, 0, threads);

  // The best cut, over the edges of all bins and the rows of the open ones.
  Sums below, cut;
  double best = -1.0;
  const auto look = [&] {
    if (!below.count || !(gain(below) > best)) return;
    best = gain(below);
    cut = below;
  };
  i64 at = 0;
  const auto walk = [&](i64 end) {  // over the sorted rows up to `end`
    for (i64 start = at; at < end; ++at) {
      if (at == start || key[at] != key[at - 1]) look();
      below.add(static_cast<i64>(key[at] ^ kSign));
    }
  };
  if (sorted) walk(n);
  for (i64 q = 0; q < table.size(); ++q) {
    if (!table[q].count) continue;
    if (open[static_cast<std::size_t>(q)]) {
      walk(at + table[q].count);
    } else {
      look();
      below.add(table[q]);
    }
  }
  if (!cut.count) return;
  const Sums above = cut.rest(all);
  const __int128 far = static_cast<__int128>(above.sum) * cut.count - static_cast<__int128>(cut.sum) * above.count;
  const double gap = static_cast<double>(far) / (static_cast<double>(cut.count) * static_cast<double>(above.count)) / units;
  out[0] = static_cast<double>(cut.count);
  out[1] = gap * gap;
  out[2] = cut.variance() / units / units;
  out[3] = above.variance() / units / units;
}

// l += A S A' for r directions A, given as the right factor A' (d x r).
inline void add_projected(const Loader& load, const Block& b, const double* axes, const RightFactor& upright, i64 r, i64 d, double* l, int threads,
                          const RightFactor* lifted_upright = nullptr) {
  if (b.dense) {
    Buffer<double> y(r * d), s(r * r);
    product(axes, r, d, b.dense, d, y.data(), threads);
    parallel_for(r, kStrip, threads_for(r * r * d, i64{1} << 18, threads), [&](i64 lo, i64 hi, int) { upright.multiply(y.data() + lo * d, hi - lo, s.data() + lo * r); });
    for (i64 e = 0; e < r * r; ++e) l[e] += s[e];
    return;
  }
  Buffer<double> lifted, middle, turned;
  const double* mean = load.lift(b.mean, 1, middle, threads);
  d = load.columns();
  const RightFactor* active = lifted_upright;
  std::unique_ptr<RightFactor> own;
  if (!active) {
    const double* wide = load.lift(axes, r, lifted, threads);
    if (wide != axes) {
      turned.reset(d * r);
      transpose(wide, r, d, turned.data(), threads);
      own = std::make_unique<RightFactor>(turned.data(), d, r, threads);
      active = own.get();
    } else {
      active = &upright;
    }
  }
  add_scatter(b.count, r, [&](i64 lo, i64 hi, double* out) {
    std::vector<double> z(static_cast<std::size_t>((hi - lo) * d));
    load.plain(b.rows + lo, hi - lo, mean, z.data());
    active->multiply(z.data(), hi - lo, out);
  }, l, threads, r * d / 4);
}

}  // namespace fissure
