
// --------------------------------------------------------------------- graph
// Neighbour prefixes for one ranking, or for the spread-corrected and the
// plain ranking together. dist keeps the first `columns` radii of the first
// ranking; dilation returns the mean log radius ratio of the last one.
extern "C" int fissure_ranked(const Source* sites, const double* spread, i64 k, i64 columns, u16* idx, double* dist, u16* plain, double* dilation,
                              double* saved, int threads) {
  return guard([&] {
    const i64 n = sites->n;
    Ranking want[2];
    want[0].k = want[1].k = k;
    want[0].ref_spread = want[0].query_spread = spread;
    const int wants = spread ? 2 : 1;
    std::vector<double> logs(static_cast<std::size_t>(n), 0.0);
    nearest(*sites, *sites, want, wants, threads, [&](int w, i64 i, const u32* id, const double* d2, i64) {
      u16* out = (w ? plain : idx) + i * k;
      for (i64 c = 0; c < k; ++c) out[c] = static_cast<u16>(id[c]);
      if (!w) {
        if (saved) std::copy_n(d2, k, saved + i * k);
        for (i64 c = 0; c < columns; ++c) dist[i * columns + c] = std::sqrt(d2[c]);
      }
      if (w + 1 == wants && columns > 1) {
        const double outer = std::sqrt(d2[columns - 1]);
        double s = 0.0;
        if (outer > 0.0) {
          for (i64 c = 0; c + 1 < columns; ++c) s += std::log(outer / std::sqrt(d2[c]));
        }
        logs[static_cast<std::size_t>(i)] = s;
      }
    });
    double total = 0.0;
    for (double v : logs) total += v;
    *dilation = columns > 1 ? total / (static_cast<double>(n) * static_cast<double>(columns - 1)) : -1.0;
  });
}

extern "C" int fissure_neighbours(const Source* sites, const double* spread, i64 k, i64 columns, u16* idx, double* dist, u16* plain, double* dilation,
                                  int threads) {
  return fissure_ranked(sites, spread, k, columns, idx, dist, plain, dilation, nullptr, threads);
}

extern "C" int fissure_balance(const u16* idx, const double* dist, i64 n, i64 stride, i64 columns, double dimension, double* width,
                               i64* population, double* inverse, i64* state, int threads) {
  return guard([&] { balance(idx, dist, n, stride, columns, dimension, width, population, inverse, state, threads); });
}

// Frozen prediction scale from the first m plain radii of each site.
extern "C" int fissure_shell(const Source* sites, const u16* idx, i64 stride, i64 m, double* rho, double* tau, int threads) {
  return guard([&] {
    parallel_for(sites->n, 1024, threads, [&](i64 a, i64 b, int) {
      Gauge gauge(*sites, *sites);
      for (i64 i = a; i < b; ++i) {
        gauge.stand(i);
        const double nearest = gauge(idx[i * stride]);
        auto level = [&](i64 t) { return gauge(idx[i * stride + t]) - nearest; };
        const double shell = m % 2 ? level(m / 2) : (level(m / 2 - 1) + level(m / 2)) / 2.0;
        rho[i] = std::sqrt(nearest);
        tau[i] = std::max(shell, kEps * (nearest + kEps));
      }
    });
  });
}

extern "C" void* fissure_connections(const Source* sites, const double* spread, const i64* count, const u16* idx, i64 stride, i64 columns,
                                     const double* width, const i64* population, const double* inverse, const i64* state, const double* saved,
                                     int threads) {
  auto g = std::make_unique<Contacts>();
  const int status = guard([&] {
    build_contacts(*sites, spread, idx, stride, columns, Support{count, width, population, inverse, state}, *g, threads, saved);
  });
  return status ? nullptr : g.release();
}
extern "C" void* fissure_contacts(const Source* sites, const double* spread, const i64* count, const u16* idx, i64 stride, i64 columns,
                                  const double* width, const i64* population, const double* inverse, const i64* state, int threads) {
  return fissure_connections(sites, spread, count, idx, stride, columns, width, population, inverse, state, nullptr, threads);
}
extern "C" void fissure_contacts_view(void* handle, i64* nnz, const i64** ptr, const u16** col, const double** w, const double** v, double* clock) {
  const auto* g = static_cast<const Contacts*>(handle);
  *nnz = g->ptr[g->n];
  *ptr = g->ptr.data();
  *col = g->col.data();
  *w = g->w.data();
  *v = g->v.data();
  *clock = g->clock;
}
extern "C" void fissure_contacts_free(void* handle) { delete static_cast<Contacts*>(handle); }

// The part of the contact measure among some sites, listed in ascending order, with squared lengths times `scale`.
extern "C" void* fissure_restrict(void* handle, i64 m, const i64* site, double scale, int threads) {
  auto part = std::make_unique<Contacts>();
  const int status = guard([&] {
    const Contacts& g = *static_cast<const Contacts*>(handle);
    std::vector<i32> rank(static_cast<std::size_t>(g.n), -1);
    for (i64 t = 0; t < m; ++t) rank[static_cast<std::size_t>(site[t])] = static_cast<i32>(t);
    part->n = m;
    part->clock = g.clock;
    part->ptr.reset(m + 1);
    part->v.reset(m);
    parallel_for(m, 1024, threads, [&](i64 a, i64 b, int) {
      for (i64 t = a; t < b; ++t) {
        i64 kept = 0;
        for (i64 p = g.ptr[site[t]]; p < g.ptr[site[t] + 1]; ++p) kept += rank[g.col[p]] >= 0;
        part->ptr[t + 1] = kept;
        part->v[t] = g.v[site[t]] * scale;
      }
    });
    for (i64 t = 0; t < m; ++t) part->ptr[t + 1] += part->ptr[t];
    part->col.reset(std::max<i64>(1, part->ptr[m]));
    part->w.reset(std::max<i64>(1, part->ptr[m]));
    parallel_for(m, 1024, threads, [&](i64 a, i64 b, int) {
      for (i64 t = a; t < b; ++t) {
        i64 at = part->ptr[t];
        for (i64 p = g.ptr[site[t]]; p < g.ptr[site[t] + 1]; ++p) {
          const i32 other = rank[g.col[p]];
          if (other < 0) continue;
          part->col[at] = static_cast<u16>(other);
          part->w[at++] = g.w[p];
        }
      }
    });
  });
  return status ? nullptr : part.release();
}

// Connected components, numbered by smallest site.
extern "C" i64 fissure_components(i64 n, const i64* ptr, const u16* col, i32* labels, int threads) {
  i64 count = -1;
  guard([&] {
    const Labels z = components(Csr{n, ptr, col, nullptr}, Labels(static_cast<std::size_t>(n), 0), threads);
    std::copy(z.begin(), z.end(), labels);
    count = label_count(z);
  });
  return count;
}
