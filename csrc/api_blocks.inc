
// -------------------------------------------------------------------- blocks
// All rows of a measure, normalized, on its axes.
extern "C" int fissure_read(const Measure* m, double* out, int threads) {
  return guard([&] {
    const Loader load(*m, threads);
    const i64 d = m->dimension();
    parallel_for(m->n, 64, threads, [&](i64 a, i64 b, int) { load(nullptr, a, b - a, out + a * d); });
  });
}
extern "C" i64 fissure_window() { return RowPages::kBytes; }

// The first pass over the proposals writes their rows contiguously.
extern "C" void* fissure_block_pages(void* input, i64 file, i64 table) {
  std::unique_ptr<BlockPages> p;
  guard([&] { p = std::make_unique<BlockPages>(static_cast<int>(file), static_cast<RowPages*>(input), table != 0); });
  return p.release();
}
extern "C" void fissure_block_pages_free(void* pages) { delete static_cast<BlockPages*>(pages); }

// Blocks are given by the site of every row and the label of every site; `item` returns their rows, block after block. Scatter
// matrices are filled where one is asked for.
extern "C" int fissure_moments(const Measure* m, const u32* order, const u16* owner, const i32* label, i64 k, u32* item, double* mean, double* radial,
                               double* trace, double* const* scatter, int threads) {
  return guard([&] {
    const Blocks blocks(order, m->n, owner, label, k);
    std::copy_n(blocks.item.data(), m->n, item);
    bool computed = false;
    if (m->pages && m->pages->input) {
      const bool table = m->pages->projected;
      const i64 d = m->source->d, width = table ? m->r : d;
      std::unique_ptr<RightFactor> factor;
      if (table) factor = std::make_unique<RightFactor>(m->axes, d, width, threads);
      m->pages->assign(*m->source, m->n, width, blocks.item.data(), blocks.start.data(), k, threads, [&](i64 first, i64 count, double* out) {
        parallel_for(count, 1024, threads, [&](i64 lo, i64 hi, int) {
          if (!table) {
            m->pages->input->load(*m->source, first + lo, first + hi, out + lo * d);
            return;
          }
          Buffer<double> x(kBatch * d);
          for (i64 a = lo; a < hi; a += kBatch) {
            const i64 rows = std::min<i64>(kBatch, hi - a);
            m->pages->input->load(*m->source, first + a, first + a + rows, x.data());
            factor->multiply(x.data(), rows, out + a * width);
          }
        });
      });
      if (!m->axes && m->pages->storage()) {
        computed = m->pages->storage()->reduce(blocks.start.data(), k, mean, radial, trace, scatter);
      }
    }
    if (!computed) block_moments(*m, blocks, k, mean, radial, trace, scatter, threads);
  });
}
extern "C" int fissure_whitened(const Measure* m, const u32* order, const u16* owner, const i32* label, i64 k, const double* mean, const void* metric,
                                double* second, double* fourth, int threads) {
  return guard(
      [&] { whitened_moments(*m, Blocks(order, m->n, owner, label, k), k, mean, *static_cast<const Metric*>(metric), second, fourth, threads); });
}
extern "C" int fissure_projected_moments(const Measure* m, const u32* order, const u16* owner, const i32* label, i64 k, const double* mean,
                                         const void* metric, double* second, double* fourth, void* device, int threads) {
  return guard([&] {
    const Blocks blocks(order, m->n, owner, label, k);
    const auto& transform = *static_cast<const Metric*>(metric);
    if (device && (!m->axes || (m->pages && m->pages->projected))) {
      auto& projection = *static_cast<Projection*>(device);
      if (projection.whitened(blocks, k, mean, transform, second, fourth)) {
        return;
      }
    }
    whitened_moments(*m, blocks, k, mean, transform, second, fourth, threads);
  });
}
extern "C" int fissure_pooled(const Measure* m, const Block* block, i64 k, const double* mean, double* out, int threads) {
  return guard([&] { sum_scatter(Loader(*m, threads), block, k, m->dimension(), mean, out, threads); });
}
extern "C" int fissure_concentration(const Measure* m, const Block* block, i64 k, const void* metric, const double* second,
                                     const double* fourth, double* log_ratio, double* variance, int threads) {
  return guard([&] {
    concentration(Loader(*m, threads), block, k, m->dimension(), *static_cast<const Metric*>(metric), second, fourth, log_ratio, variance, threads);
  });
}
extern "C" int fissure_scatter(const Measure* m, const Block* block, double* out, int threads) {
  return guard([&] { block_scatter(Loader(*m, threads), *block, m->dimension(), out, threads); });
}
extern "C" int fissure_forms(const Measure* m, const Block* block, const double* v, i64 q, double* out, int threads) {
  return guard([&] {
    const bool computed = !m->axes && m->pages && m->pages->forms(block->rows, block->count, block->mean, v, q, out);
    if (!computed) forms(Loader(*m, threads, false), *block, v, q, m->dimension(), out, threads);
  });
}
// Squared norm of the scatter matrix of a block.
extern "C" int fissure_square(const Measure* m, const Block* block, double* square, int threads) {
  return guard([&] { *square = inner(Loader(*m, threads, false), *block, *block, m->dimension(), threads); });
}
extern "C" int fissure_line(const Measure* m, const Block* a, const Block* b, const double* v, double within, double* out, int threads) {
  return guard([&] { line(Loader(*m, threads, false), *a, *b, v, m->dimension(), within, out, threads); });
}
// Optional device storage for repeated large projections. A device without
// room for the entire measure leaves every line to the processor.
extern "C" void* fissure_projection(const Measure* m, const u32* item, const i64* counts, i64 k, int threads) {
  if (m->n <= kSorted || std::endian::native != std::endian::little || m->source->d > 32 * 65535) return nullptr;
  Gpu* gpu = Gpu::get();
  if (!gpu) return nullptr;
  std::unique_ptr<Projection> p;
  guard(
      [&] { p = std::make_unique<Projection>(*gpu, *m->source, m->order, item, counts, m->n, k, m->pages, detail::kFine, detail::kHalf, threads); });
  return p.release();
}
extern "C" void fissure_projection_free(void* p) { delete static_cast<Projection*>(p); }
extern "C" int fissure_cached_line(const Measure* m, const Block* a, const Block* b, const double* v, double within, double* out, void* p,
                                   const i32* groups, i64 ranges, int threads) {
  return guard([&] {
    line(Loader(*m, threads, false), *a, *b, v, m->dimension(), within, out, threads, static_cast<Projection*>(p), groups, static_cast<int>(ranges));
  });
}
// Two blocks a, b with scatter matrices A, B: chart = X (A + B) X' for the
// directions X (r x d), toward = v A and v B for one more direction v, and
// their inner product. When both matrices are at hand, `deviation` is the
// squared norm of A + B less its mean diagonal; otherwise it is negative.
extern "C" int fissure_block_chart(const Measure* m, const Block* b, const double* directions, const void* upright, const void* lifted_upright,
                                   i64 r, double* chart, int threads) {
  return guard([&] {
    std::fill(chart, chart + r * r, 0.0);
    if (!r) return;
    const Loader load(*m, threads, false);
    const i64 d = m->dimension();
    add_projected(load, *b, directions, *static_cast<const RightFactor*>(upright), r, d, chart, threads,
                  static_cast<const RightFactor*>(lifted_upright));
  });
}
extern "C" int fissure_meet(const Measure* m, const Block* a, const Block* b, const double* directions, const void* upright, i64 r,
                            const double* v, double trace, double* chart, double* toward, double* shared, double* deviation, int threads) {
  return guard([&] {
    const Loader load(*m, threads, !a->dense != !b->dense);  // one matrix: rows of the other on its axes
    const i64 d = m->dimension();
    if (r) std::fill(chart, chart + r * r, 0.0);
    int at = 0;
    for (const Block* one : {a, b}) {
      if (r) add_projected(load, *one, directions, *static_cast<const RightFactor*>(upright), r, d, chart, threads);
      act(load, *one, v, 1, d, toward + d * at++, threads);
    }
    *shared = inner(load, *a, *b, d, threads);
    *deviation = -1.0;
    if (!a->dense || !b->dense) return;
    const double level = trace / static_cast<double>(d);
    *deviation = parallel_sum(d, std::max<i64>(1, (i64{1} << 15) / d), threads, [&](i64 lo, i64 hi) {
      double sum = 0.0;
      for (i64 i = lo; i < hi; ++i) {
        for (i64 j = 0; j < d; ++j) {
          const double e = a->dense[i * d + j] + b->dense[i * d + j] - (i == j ? level : 0.0);
          sum += e * e;
        }
      }
      return sum;
    });
  });
}
extern "C" void* fissure_upright(const double* w, i64 d, i64 p, int threads) {
  std::unique_ptr<RightFactor> f;
  guard([&] { f = std::make_unique<RightFactor>(w, d, p, threads); });
  return f.release();
}
extern "C" void fissure_upright_free(void* handle) { delete static_cast<RightFactor*>(handle); }

extern "C" void* fissure_metric(const double* pooled, i64 d, const double* centres, i64 k, double n, double* free_dimension, int threads) {
  std::unique_ptr<Metric> m;
  guard([&] { m = std::make_unique<Metric>(pooled, d, centres, k, n, threads); });
  if (!m || !m->valid()) return nullptr;
  *free_dimension = m->free_dimension();
  return m.release();
}
extern "C" void fissure_metric_free(void* handle) { delete static_cast<Metric*>(handle); }
extern "C" int fissure_measure(const void* handle, double* x, i64 m, int threads) {
  return guard([&] { static_cast<const Metric*>(handle)->apply(x, m, threads); });
}

extern "C" int fissure_longest(const Measure* m, const Block* block, double* value, int threads) {
  return guard([&] { *value = longest(Loader(*m, threads, false), *block, m->dimension(), threads); });
}
