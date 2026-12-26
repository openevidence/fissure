
// ---------------------------------------------------------------------- rows
extern "C" int fissure_extent(const Source* s, double* low, double* high, i32* finite, int threads) {
  return guard([&] { *finite = extent(*s, low, high, threads); });
}
extern "C" int fissure_totals(const Source* s, i64* sums, int threads) {
  return guard([&] { exact_sums(*s, sums, threads); });
}
extern "C" int fissure_order(const Source* s, u32* order, u8* repeated, int threads) {
  return guard([&] { canonical_order(*s, order, repeated, threads); });
}
extern "C" int fissure_digest(const Source* s, u64* out, int threads) {
  return guard([&] { *out = digest(*s, threads); });
}
// All rows, normalized.
extern "C" int fissure_load(const Source* s, double* out, int threads) {
  return guard([&] {
    parallel_for(s->n, std::max<i64>(1, 65536 / std::max<i64>(1, s->d)), threads, [&](i64 a, i64 b, int) {
      for (i64 i = a; i < b; ++i) load_normalized(*s, i, out + i * s->d);
    });
  });
}
extern "C" int fissure_sums(const Source* s, const i32* label, const i64* count, i64 k, double* sums, double* mass, int threads) {
  return guard([&] { group_sums(*s, label, count, k, sums, mass, threads); });
}
extern "C" int fissure_landmarks(const Source* s, const u32* rows, i64 atoms, i64 charts, i64 capacity, i64* chosen, int threads) {
  return guard([&] { landmarks(*s, rows, atoms, charts, capacity, chosen, threads); });
}
extern "C" int fissure_quadrature(const Source* s, const u32* order, const i64* starts, i64 atoms, i64 observations, const i64* chosen,
                                  i64 capacity, i64 whole, double* table, u32* place, i64* mass, double* spread, u16* owner, int threads) {
  return guard([&] { quadrature(*s, order, starts, atoms, observations, chosen, capacity, whole != 0, table, place, mass, spread, owner, threads); });
}

// Directions in which the rows vary: squared singular values, ascending, and,
// when there are fewer than d of them, an orthonormal basis (d x r).
extern "C" i64 fissure_span(const Source* s, const u32* rows, i64 n, double* value, double* axes, int threads) {
  i64 rank = -1;
  guard([&] {
    Buffer<double> basis;
    rank = span(n, s->d, [&](i64 a, i64 b, double* x) { load_rows(*s, b - a, [&](i64 t) { return rows[a + t]; }, x); }, value, basis, threads);
    if (basis.size()) std::copy_n(basis.data(), basis.size(), axes);
  });
  return rank;
}

// File-backed variants of the same row kernels. The descriptor is borrowed
// for the fit; no filename is looked up by the native library.
extern "C" void* fissure_pages(const Source* s, i64 file) {
  std::unique_ptr<RowPages> p;
  guard([&] { p = std::make_unique<RowPages>(*s, static_cast<int>(file)); });
  return p.release();
}
extern "C" void fissure_pages_free(void* p) { delete static_cast<RowPages*>(p); }
extern "C" int fissure_retire(const Source* s) {
  return guard([&] { RowPages::retire(s->data, s->n * s->row_stride); });
}
extern "C" int fissure_paged_extent(const Source* s, double* low, double* high, i32* finite, void* p, int threads) {
  return guard([&] {
    std::fill_n(low, s->d, kInf);
    std::fill_n(high, s->d, -kInf);
    *finite = 1;
    std::vector<double> lo(static_cast<std::size_t>(s->d)), hi(static_cast<std::size_t>(s->d));
    static_cast<RowPages*>(p)->original(*s, [&](const Source& part, i64) {
      *finite &= extent(part, lo.data(), hi.data(), threads);
      for (i64 j = 0; j < s->d; ++j) {
        low[j] = std::min(low[j], lo[j]);
        high[j] = std::max(high[j], hi[j]);
      }
    });
  });
}
extern "C" int fissure_paged_totals(const Source* s, i64* sums, void* p, int threads) {
  return guard([&] {
    std::fill_n(sums, s->d * kDigits, 0);
    std::vector<i64> digits(static_cast<std::size_t>(s->d * kDigits));
    static_cast<RowPages*>(p)->original(*s, [&](const Source& part, i64) {
      exact_sums(part, digits.data(), threads);
      for (i64 j = 0; j < s->d * kDigits; ++j) sums[j] += digits[j];
    });
  });
}
// The bit dictionary is owned by the page reader, not by a fitted model.
extern "C" int fissure_paged_runs(const u8* repeated, i64 n, i64 atoms, void* p, int threads) {
  return guard([&] { static_cast<RowPages*>(p)->runs.index(repeated, n, atoms, threads); });
}
extern "C" int fissure_paged_sites(const u32* order, i64 n, i64 atoms, u32* rows, i64* mass, u16* owner, void* p, int threads) {
  return guard([&] {
    const auto& pages = *static_cast<RowPages*>(p);
    const auto& runs = pages.runs;
    const i64 window = RowPages::kBytes / sizeof(u32);
    for (i64 first = 0; first < n; first += window) {
      const i64 count = std::min(window, n - first);
      parallel_for(count, 1 << 16, threads, [&](i64 lo, i64 hi, int) {
        for (i64 i = first + lo; i < first + hi; ++i) {
          const i64 atom = runs.atom(i);
          owner[order[i]] = static_cast<u16>(atom);
          if (!i || runs.atom(i - 1) != atom) rows[atom] = order[i];
        }
      });
      if (pages.separate()) RowPages::retire(order + first, count * sizeof(u32));
    }
    for (i64 a = 0; a < atoms; ++a) mass[a] = (a + 1 == atoms ? n : runs.first(a + 1)) - runs.first(a);
  });
}
extern "C" int fissure_spilled_order(const Source* s, u32* order, u8* repeated, void* p, int threads) {
  return guard([&] { static_cast<RowPages*>(p)->disk_order(*s, order, repeated, threads); });
}
extern "C" int fissure_paged_order(const Source* s, u32* order, u8* repeated, void* p, int threads) {
  return guard([&] {
    canonical_order(*s, order, repeated, threads, static_cast<RowPages*>(p));
    RowPages::retire(s->data, s->n * s->row_stride);
  });
}
// The permutation is an immutable temporary mapping when kept separately.
extern "C" int fissure_spilled_arrange(const Source* s, const u32* order, void* p, int threads) {
  return guard([&] { static_cast<RowPages*>(p)->arrange(*s, order, threads, true); });
}
extern "C" int fissure_retire_index(const void* first, i64 bytes) {
  return guard([&] { RowPages::retire(first, bytes); });
}
extern "C" int fissure_save(i64 file, i64 offset, i64 bytes, u8* rows) {
  return guard([&] { RowPages::transfer(static_cast<int>(file), true, offset, rows, bytes); });
}
extern "C" int fissure_paged_arrange(const Source* s, const u32* order, void* p, int threads) {
  return guard([&] { static_cast<RowPages*>(p)->arrange(*s, order, threads); });
}
// Keep the geometric cover for both stages. A file-backed source uses its
// page reader; otherwise all temporary search state lives in this call.
extern "C" int fissure_support(const Source* s, const u32* order, const u32* rows, const i64* starts, i64 atoms, i64 n, i64 charts, i64 capacity,
                               i64 whole, double* table, u32* place, i64* mass, double* spread, u16* owner, void* pages, int threads) {
  return guard([&] {
    auto* stream = static_cast<RowPages*>(pages);
    PilotCover cover;
    Buffer<i64> chosen(capacity);
    landmarks(*s, rows, atoms, charts, capacity, chosen.data(), threads, stream, starts, &cover);
    quadrature(*s, order, starts, atoms, n, chosen.data(), capacity, whole != 0, table, place, mass, spread, owner, threads, stream, &cover);
  });
}
extern "C" i64 fissure_paged_span(const Source* s, const u32*, i64 n, double* value, double* axes, void* p, int threads) {
  i64 rank = -1;
  guard([&] {
    Buffer<double> basis;
    auto& pages = *static_cast<RowPages*>(p);
    const double* gram = s->columns ? nullptr : pages.gram.data();
    rank = span(
        n, s->d, [&](i64 a, i64 b, double* x) { pages.load(*s, a, b, x); }, value, basis, threads, gram);
    if (basis.size()) std::copy_n(basis.data(), basis.size(), axes);
    pages.release();
  });
  return rank;
}

extern "C" int fissure_gather_sites(const Source* s, const u32* rows, i64 count, void* out) {
  return guard([&] {
    RowPages pages(*s, -1);
    Buffer<u8> data;
    const Source sites = pages.references(*s, rows, count, data);
    std::memcpy(out, sites.data, static_cast<std::size_t>(count * sites.row_stride));
  });
}

// A run of interleaved component ids could otherwise read the same input
// pages once for every component. Write each row once, in the same stable
// order as item, using only the current source and destination windows.
extern "C" int fissure_stage(const Source* s, const i64* start, const u32* item, i64 k, i64 file, int threads) {
  return guard([&] {
    const i64 stride = s->row_stride, width = std::max<i64>(1, RowPages::kBytes / stride);
    Buffer<u8> window(std::min(s->n, width) * stride);
    Buffer<i64> read(k), position(k + 1);
    std::copy_n(start, k, read.data());
    RowPages input(*s, -1);
    input.original(*s, [&](const Source& page, i64 first) {
      const i64 limit = first + page.n;
      for (i64 c = 0; c < k; ++c) {
        const u32* from = item + read[c];
        const auto to = std::lower_bound(from, item + start[c + 1], static_cast<u32>(limit));
        position[c + 1] = position[c] + (to - from);
      }
      if (position[k] != page.n) throw std::logic_error("Incomplete source partition.");
      Pool::instance().run(k, threads, [&](i64 c, int) {
        const i64 count = position[c + 1] - position[c];
        if (!count) return;
        const u32* from = item + read[c];
        u8* buffer = window.data() + position[c] * stride;
        const auto* raw = static_cast<const u8*>(page.data);
        for (i64 i = 0; i < count; ++i) std::memcpy(buffer + i * stride, raw + (from[i] - first) * stride, stride);
        RowPages::transfer(static_cast<int>(file), true, read[c] * stride, buffer, count * stride);
        read[c] += count;
      });
    });
  });
}
extern "C" int fissure_unstage(i64 file, i64 offset, i64 bytes, u8* rows) {
  return guard([&] { RowPages::transfer(static_cast<int>(file), false, offset, rows, bytes); });
}
