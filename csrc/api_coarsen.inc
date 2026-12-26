
// ------------------------------------------------------------------ coarsen
extern "C" void* fissure_arrange(i64 n, const i64* ptr, const u16* col, const double* w, const double* v, const i32* label, i64 k, int threads) {
  std::unique_ptr<Solver> g;
  guard([&] { g = std::make_unique<Solver>(Csr{n, ptr, col, w}, v, label, k, threads); });
  return g.release();
}
extern "C" void* fissure_arrange_device(i64 n, const i64* ptr, const u16* col, const double* w, const double* v, const i32* label, i64 k,
                                        int threads) {
  std::unique_ptr<Solver> g;
  guard([&] { g = std::make_unique<Solver>(Csr{n, ptr, col, w}, v, label, k, threads, true); });
  return g.release();
}
extern "C" void fissure_arrange_free(void* handle) { delete static_cast<Solver*>(handle); }

// Contacts that keep one thread busy.
extern "C" i64 fissure_pair_grain() { return Solver::kPerThread; }

// Geometry of `pairs` pairs. blocks[start[2q]:start[2q+1]] lists the proposals
// on the left of pair q, blocks[start[2q+1]:start[2q+2]] those on its right.
extern "C" int fissure_pairs(void* handle, i64 pairs, const i64* start, const i32* blocks, double* out, int threads) {
  return guard([&] { static_cast<Solver*>(handle)->pairs(pairs, start, blocks, out, threads); });
}

// The same for single blocks against all other conducting proposals as one
// conductor without end. blocks[start[q]:start[q+1]] lists the proposals of
// block q, conducts[b] tells whether proposal b takes part.
extern "C" int fissure_mouths(void* handle, i64 count, const i64* start, const i32* blocks, const u8* conducts, double* out, int threads) {
  return guard([&] { static_cast<Solver*>(handle)->mouths(count, start, blocks, conducts, out, threads); });
}

// Resolved change of scale between two ends of a two-step walk: the ends of a
// common middle vertex, in the observed against the exchanged order. The
// squared Gaussian affinity of two scales a, b is (4ab / (a + b)^2)^dimension.
extern "C" int fissure_exchange(i64 k, const i64* ptr, const i32* col, const double* w, const double* volume, const double* scale,
                                double dimension, double* shift, int threads) {
  return guard([&] {
    parallel_for(k, 8, threads, [&](i64 lo, i64 hi, int) {
      for (i64 i = lo; i < hi; ++i) {
        const double a = scale[i];
        double sum = 0.0;
        for (i64 s = ptr[i]; s < ptr[i + 1]; ++s) {
          const i32 middle = col[s];
          double endpoint = 0.0;
          for (i64 t = ptr[middle]; t < ptr[middle + 1]; ++t) {
            const double b = scale[col[t]];
            const double distance = (a - b) * (a - b) / (a * b);
            endpoint += w[t] * (-std::expm1(-dimension * std::log1p(0.25 * distance)) * distance);
          }
          sum += w[s] * (endpoint / volume[middle]);
        }
        shift[i] = std::log1p(sum / volume[i]);
      }
    });
  });
}

// Nearest-neighbour chains for weighted Ward linkage: reciprocal neighbours
// can be joined at once because an increase never shrinks. mass and centres
// are overwritten; ties favour the preceding link.
extern "C" int fissure_ward(i64 k, i64 d, double* mass, double* centre, i64* joins, double* height) {
  return guard([&] {
    std::vector<double> last(static_cast<std::size_t>(k), 0.0);
    std::vector<i64> chain(static_cast<std::size_t>(k));
    i64 length = 0;
    for (i64 step = 0; step + 1 < k; ++step) {
      if (!length) {
        chain[0] = 0;  // the smaller index always survives
        length = 1;
      }
      i64 i, j;
      double best;
      for (;;) {
        i = chain[static_cast<std::size_t>(length - 1)];
        const i64 previous = length > 1 ? chain[static_cast<std::size_t>(length - 2)] : -1;
        best = kInf;
        j = -1;
        for (i64 other = 0; other < k; ++other) {
          if (other == i || mass[other] == 0.0) continue;
          const double cost = detail::gap(centre + i * d, centre + other * d, d, 1.0) / (1.0 / mass[i] + 1.0 / mass[other]);
          if (cost < best || (cost == best && other == previous)) {
            best = cost;
            j = other;
          }
        }
        if (j == previous) break;
        chain[static_cast<std::size_t>(length++)] = j;
      }
      length -= 2;
      if (i > j) std::swap(i, j);
      joins[2 * step] = i;
      joins[2 * step + 1] = j;
      // A pair is never joined before its children, even at a round-off tie.
      last[static_cast<std::size_t>(i)] = std::max({best, last[static_cast<std::size_t>(i)], last[static_cast<std::size_t>(j)]});
      height[step] = last[static_cast<std::size_t>(i)];
      mass[i] += mass[j];
      const double share = mass[j] / mass[i];
      for (i64 h = 0; h < d; ++h) centre[i * d + h] += (centre[j * d + h] - centre[i * d + h]) * share;
      mass[j] = 0.0;
    }
  });
}

// Conductance between blocks i and j when every other block floats. Removing a
// node joins its neighbours in proportion to their links (the star-mesh rule),
// so conductances are only ever added. Sparse nodes leave first. q is k x k,
// symmetric, and is overwritten.
extern "C" int fissure_bypass(i64 k, double* q, i64 i, i64 j, double* conductance) {
  return guard([&] {
    std::vector<i64> live, near, degree(static_cast<std::size_t>(k), 0);
    for (i64 a = 0; a < k; ++a) {
      for (i64 b = 0; b < k; ++b) degree[static_cast<std::size_t>(a)] += a != b && q[a * k + b] > 0.0;
      if (a != i && a != j && degree[static_cast<std::size_t>(a)]) live.push_back(a);
    }
    std::vector<u8> gone(static_cast<std::size_t>(k), 0);
    while (!live.empty()) {
      std::size_t at = 0;
      for (std::size_t t = 1; t < live.size(); ++t) {
        if (degree[static_cast<std::size_t>(live[t])] < degree[static_cast<std::size_t>(live[at])]) at = t;
      }
      const i64 c = live[at];
      live.erase(live.begin() + static_cast<std::ptrdiff_t>(at));
      gone[static_cast<std::size_t>(c)] = 1;
      near.clear();
      double total = 0.0;
      for (i64 a = 0; a < k; ++a) {
        if (gone[static_cast<std::size_t>(a)] || !(q[c * k + a] > 0.0)) continue;
        near.push_back(a);
        total += q[c * k + a];
      }
      for (i64 a : near) {
        const double share = q[c * k + a] / total;
        double* row = q + a * k;
        for (i64 b : near) {
          if (a == b) continue;
          degree[static_cast<std::size_t>(a)] += row[b] == 0.0;
          row[b] += share * q[c * k + b];
        }
        --degree[static_cast<std::size_t>(a)];
      }
    }
    *conductance = q[i * k + j];
  });
}

// Rows of every component, in ascending order.
extern "C" int fissure_partition(i64 n, const u16* owner, const i32* component, i64 k, i64* start, u32* item) {
  return guard([&] {
    std::fill(start, start + k + 1, i64{0});
    for (i64 i = 0; i < n; ++i) ++start[component[owner[i]] + 1];
    for (i64 c = 0; c < k; ++c) start[c + 1] += start[c];
    std::vector<i64> at(start, start + k);
    for (i64 i = 0; i < n; ++i) item[at[static_cast<std::size_t>(component[owner[i]])]++] = static_cast<u32>(i);
  });
}
// Lowest value among the listed rows of every site. A null index means
// owner is already ordered by component, just like value.
extern "C" int fissure_least(i64 n, const u32* rows, const u16* owner, const i32* value, i32* least) {
  return guard([&] {
    for (i64 t = 0; t < n; ++t) {
      i32& own = least[owner[rows ? rows[t] : t]];
      own = std::min(own, value[t]);
    }
  });
}
