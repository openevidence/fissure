
// --------------------------------------------------------------------- graph
// Neighbour prefixes for one ranking, or for the spread-corrected and the
// plain ranking together. dist keeps the first `dist_cols` radii of the first
// ranking; dilation returns the mean log radius ratio of the first `columns`
// entries of the last ranking.
extern "C" int fissure_neighbours(const Source* sites, const double* spread, i64 k, i64 columns, i64 dist_cols, u16* idx, double* dist,
                                  u16* plain, double* dilation, int threads) {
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
        for (i64 c = 0; c < dist_cols; ++c) dist[i * dist_cols + c] = std::sqrt(d2[c]);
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

extern "C" int fissure_balance(const Source* sites, const double* spread, const u16* idx, const double* dist, i64 n, i64 stride,
                               i64 dist_cols, double dimension, double* width, i64* population, double* inverse, i64* state, int threads) {
  return guard([&] { balance(*sites, spread, idx, dist, n, stride, dist_cols, dimension, width, population, inverse, state, threads); });
}

// Frozen prediction scale from the first m plain radii of each site.
extern "C" int fissure_shell(const Source* sites, const u16* idx, i64 stride, i64 m, double* rho, double* tau, int threads) {
  return guard([&] {
    const i64 d = sites->d;
    parallel_for(sites->n, 1024, threads, [&](i64 a, i64 b, int) {
      Gauge gauge(*sites, *sites);
      std::vector<double> x(static_cast<std::size_t>(d));
      for (i64 i = a; i < b; ++i) {
        load_normalized(*sites, i, x.data());
        gauge.stand(i);
        const double nearest = gauge(idx[i * stride]);
        auto level = [&](i64 t) { return gauge(idx[i * stride + t]) - nearest; };
        const double raw_shell = m % 2 ? level(m / 2) : (level(m / 2 - 1) + level(m / 2)) / 2.0;
        const double slack0 = wilkinson_slack(d, std::sqrt(squared_norm(x.data(), d)), nearest);
        const double shell = raw_shell <= slack0 ? 0.0 : raw_shell;
        rho[i] = std::sqrt(nearest);
        tau[i] = std::max(shell, kEps * (nearest + kEps));
      }
    });
  });
}

extern "C" void* fissure_contacts(const Source* sites, const double* spread, const i64* count, const u16* idx, i64 stride, i64 columns,
                                  const double* width, const i64* population, const double* inverse, const i64* state, int threads) {
  auto g = std::make_unique<Contacts>();
  const int status = guard([&] {
    build_contacts(*sites, spread, idx, stride, columns, Support{count, width, population, inverse, state}, *g, threads);
  });
  return status ? nullptr : g.release();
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
