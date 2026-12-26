// The indexed empirical measure: location, unit, canonical order, quadrature.
#pragma once
#include "moving.hpp"
#include "gpu.hpp"
#include "spectrum.hpp"
#include "pages.hpp"

namespace fissure {

// Column ranges of the raw matrix. Returns false on a non-finite entry.
inline bool extent(const Source& s, double* low, double* high, int threads) {
  const i64 d = s.d;
  std::fill(low, low + d, kInf);
  std::fill(high, high + d, -kInf);
  std::mutex lock;
  std::atomic<bool> finite{true};
  parallel_for(s.n, std::max<i64>(1, (i64{1} << 18) / d), threads, [&](i64 a, i64 b, int) {
    std::vector<double> x(static_cast<std::size_t>(d)), lo(static_cast<std::size_t>(d), kInf), hi(static_cast<std::size_t>(d), -kInf);
    for (i64 i = a; i < b; ++i) {
      load_raw(s, i, x.data());
      double probe = 0.0;
      for (i64 k = 0; k < d; ++k) {
        const double v = x[static_cast<std::size_t>(k)];
        lo[static_cast<std::size_t>(k)] = std::min(lo[static_cast<std::size_t>(k)], v);
        hi[static_cast<std::size_t>(k)] = std::max(hi[static_cast<std::size_t>(k)], v);
        probe += v - v;  // zero unless some entry is infinite or not a number
      }
      if (!(probe == 0.0)) finite.store(false, std::memory_order_relaxed);
    }
    std::lock_guard<std::mutex> guard(lock);
    for (i64 k = 0; k < d; ++k) {
      low[k] = std::min(low[k], lo[static_cast<std::size_t>(k)]);
      high[k] = std::max(high[k], hi[static_cast<std::size_t>(k)]);
    }
  });
  return finite.load();
}

// A number that changes when any raw value, or its place, does.
inline u64 digest(const Source& s, int threads) {
  std::atomic<u64> total{0};
  parallel_for(s.n, std::max<i64>(1, (i64{1} << 16) / std::max<i64>(1, s.d)), threads, [&](i64 a, i64 b, int) {
    std::vector<double> x(static_cast<std::size_t>(s.d));
    u64 sum = 0;
    for (i64 i = a; i < b; ++i) {
      load_raw(s, i, x.data());
      u64 h = static_cast<u64>(i) + 1;
      for (double v : x) {
        u64 bits;
        std::memcpy(&bits, &v, 8);
        h = (h ^ bits) * 0x9e3779b97f4a7c15u;
        h ^= h >> 32;
      }
      sum += h;
    }
    total.fetch_add(sum, std::memory_order_relaxed);
  });
  return total.load();
}

// Column sums of values in [-1, 1], exact in units of 2^-120: sums[d][4] of
// signed 30-bit digits. Adding a constant whose last bit weighs 2^-30, 2^-60, ...
// rounds the rest to that digit and leaves it in the low bits, so the result
// does not depend on the order of the rows; good for 2^32 rows.
constexpr int kDigits = 4;
inline void exact_sums(const Source& s, i64* sums, int threads) {
  const i64 d = s.d;
  std::vector<std::vector<i64>> part(static_cast<std::size_t>(std::max(1, threads)));
  parallel_for(s.n, std::max<i64>(1, (i64{1} << 16) / d), threads, [&](i64 a, i64 b, int slot) {
    std::vector<i64>& own = part[static_cast<std::size_t>(slot)];
    if (own.empty()) own.assign(static_cast<std::size_t>(d * kDigits), 0);
    std::vector<double> row(static_cast<std::size_t>(d));
    double* x = row.data();
    for (i64 i = a; i < b; ++i) {
      load_normalized(s, i, x);
      for (int q = 0; q < kDigits; ++q) {
        const double level = std::ldexp(1.5, 22 - 30 * q);
        const i64 base = std::bit_cast<i64>(level);
        i64* sum = own.data() + q * d;
        for (i64 k = 0; k < d; ++k) {
          const double t = x[k] + level;
          sum[k] += std::bit_cast<i64>(t) - base;
          x[k] -= t - level;
        }
      }
    }
  });
  std::fill(sums, sums + d * kDigits, i64{0});
  for (const auto& p : part) {
    for (std::size_t e = 0; e < p.size(); ++e) sums[(static_cast<i64>(e) % d) * kDigits + static_cast<i64>(e) / d] += p[e];
  }
}

// Stable radix sort of 64-bit keys by the bits at and above `low`.
inline void radix_sort(Buffer<u64>& key, int low, int threads) {
  const i64 n = key.size();
  Buffer<u64> other(n);
  const i64 parts = n < 65536 ? 1 : threads;
  const i64 share = (n + parts - 1) / parts;
  for (int shift = low; shift < 64; shift += 11) {
    const int bits = std::min(11, 64 - shift);
    const i64 radix = i64{1} << bits;
    std::vector<i64> count(static_cast<std::size_t>(parts * radix), 0);
    Pool::instance().run(parts, threads, [&](i64 p, int) {
      i64* c = count.data() + p * radix;
      for (i64 i = p * share; i < std::min(n, (p + 1) * share); ++i) ++c[(key[i] >> shift) & static_cast<u64>(radix - 1)];
    });
    i64 at = 0;
    for (i64 r = 0; r < radix; ++r) {
      for (i64 p = 0; p < parts; ++p) {
        i64& c = count[static_cast<std::size_t>(p * radix + r)];
        const i64 have = c;
        c = at;
        at += have;
      }
    }
    Pool::instance().run(parts, threads, [&](i64 p, int) {
      i64* c = count.data() + p * radix;
      for (i64 i = p * share; i < std::min(n, (p + 1) * share); ++i) other[c[(key[i] >> shift) & static_cast<u64>(radix - 1)]++] = key[i];
    });
    key.swap(other);
  }
}

// Order rows by squared radius, then coordinate by coordinate, then position.
// order[n] receives row ids; repeated[n] marks a row equal to its predecessor.
inline void canonical_order(const Source& s, u32* order, u8* repeated, int threads, RowPages* pages = nullptr) {
  const i64 n = s.n, d = s.d;
  int bits = 1;
  while ((i64{1} << bits) < n) ++bits;
  int guard = 0;
  while ((i64{1} << guard) <= 4 * d) ++guard;
  const double scale = std::ldexp(1.0, 64 - bits - guard);
  const u64 mask = (u64{1} << bits) - 1;
  Buffer<u64> key(n);
  // When the source is on disk, keep the radius as well as its prefix. A
  // prefix collision can then be resolved without rereading a random row.
  Buffer<double> radius(pages ? n : 0);
  auto measure = [&](const Source& part, i64 first) {
    parallel_for(part.n, std::max<i64>(1, 65536 / d), threads, [&](i64 a, i64 b, int) {
      std::vector<double> x(static_cast<std::size_t>(d));
      for (i64 i = a; i < b; ++i) {
        load_normalized(part, i, x.data());
        const double r = squared_norm(x.data(), d);
        if (pages) radius[first + i] = r;
        key[first + i] = (static_cast<u64>(r * scale) << bits) | static_cast<u64>(first + i);
      }
    });
  };
  if (pages) pages->original(s, measure);
  else measure(s, 0);
  radix_sort(key, bits, threads);
  std::vector<std::pair<i64, i64>> runs;  // equal prefixes still to be resolved
  for (i64 i = 0; i < n;) {
    i64 j = i + 1;
    while (j < n && (key[j] >> bits) == (key[i] >> bits)) ++j;
    if (j - i > 1) runs.emplace_back(i, j);
    i = j;
  }
  for (i64 i = 0; i < n; ++i) {
    order[i] = static_cast<u32>(key[i] & mask);
    repeated[i] = 0;
  }
  key.release();
  std::stable_sort(runs.begin(), runs.end(), [](const auto& a, const auto& b) { return a.second - a.first > b.second - b.first; });
  if (pages) {
    Pool::instance().run(static_cast<i64>(runs.size()), threads, [&](i64 q, int) {
      auto [lo, hi] = runs[static_cast<std::size_t>(q)];
      std::sort(order + lo, order + hi, [&](u32 a, u32 b) { return radius[a] < radius[b] || (radius[a] == radius[b] && a < b); });
      for (i64 i = lo + 1; i < hi; ++i) repeated[i] = radius[order[i - 1]] == radius[order[i]];
    });
    radius.release();
    return pages->break_ties(s, order, repeated, threads);
  }
  Pool::instance().run(static_cast<i64>(runs.size()), threads, [&](i64 q, int) {
    const i64 lo = runs[static_cast<std::size_t>(q)].first, hi = runs[static_cast<std::size_t>(q)].second;
    std::vector<double> x(static_cast<std::size_t>(d)), y(static_cast<std::size_t>(d));
    std::vector<std::pair<double, u32>> item;
    for (i64 t = lo; t < hi; ++t) {
      load_normalized(s, order[t], x.data());
      item.emplace_back(squared_norm(x.data(), d), order[t]);
    }
    std::sort(item.begin(), item.end());
    for (std::size_t a = 0; a < item.size();) {
      std::size_t b = a + 1;
      while (b < item.size() && item[b].first == item[a].first) ++b;
      if (b - a > 1) {
        auto compare = [&](u32 i, u32 j) {
          load_normalized(s, i, x.data());
          load_normalized(s, j, y.data());
          for (i64 k = 0; k < d; ++k) {
            if (x[static_cast<std::size_t>(k)] != y[static_cast<std::size_t>(k)]) return x[static_cast<std::size_t>(k)] < y[static_cast<std::size_t>(k)] ? -1 : 1;
          }
          return 0;
        };
        std::sort(item.begin() + static_cast<i64>(a), item.begin() + static_cast<i64>(b), [&](const auto& i, const auto& j) {
          const int c = compare(i.second, j.second);
          return c < 0 || (c == 0 && i.second < j.second);
        });
        for (std::size_t t = a + 1; t < b; ++t) repeated[lo + static_cast<i64>(t)] = compare(item[t - 1].second, item[t].second) == 0;
      }
      a = b;
    }
    for (std::size_t t = 0; t < item.size(); ++t) order[lo + static_cast<i64>(t)] = item[t].second;
  });
}

// ------------------------------------------------------------- landmarks
// Balanced two-level Voronoi rule. `rows` lists the distinct atoms in
// canonical order; `pilot` holds h of their positions. Fills `chosen` with the
// positions of the capacity landmarks, ascending.
inline void landmarks(const Source& s, const u32* rows, i64 atoms, i64 h, i64 capacity, i64* chosen, int threads, RowPages* pages = nullptr,
                      const i64* offsets = nullptr, PilotCover* cover = nullptr) {
  const AtomStarts starts{offsets, pages && pages->runs.present() ? &pages->runs : nullptr};
  std::vector<i64> pilot(static_cast<std::size_t>(h));
  for (i64 p = 0; p < h; ++p) {
    pilot[static_cast<std::size_t>(p)] = static_cast<i64>(static_cast<unsigned __int128>(2 * p + 1) * static_cast<unsigned __int128>(atoms) / static_cast<unsigned __int128>(2 * h));
  }
  PilotChart chart(atoms, h);
  Buffer<float> value(atoms);
  {
    std::vector<u32> seed, atom;
    Buffer<u8> copy;
    Source ref = pages ? pages->selected(s, starts, pilot.data(), h, copy, threads)
                       : select(s, h, [&](i64 p) { return rows[pilot[static_cast<std::size_t>(p)]]; }, seed);
    const bool grouped = ref.device && ref.dtype == kF32 && atoms >= capacity;
    Ranking want;
    want.k = 1;
    auto assign = [&](const Source& query, i64 first) {
      nearest(
          ref, query, &want, 1, threads,
          [&](int, i64 i, const u32* id, const double* d2, i64) {
            chart.set(first + i, id[0]);
            value[first + i] = static_cast<float>(std::sqrt(d2[0]));
          },
          grouped);
    };
    if (pages) {
      const bool all = s.n == atoms && !starts && s.n > s.d && s.d <= tile_rows(s.d);
      if (all) pages->gram.reset(s.d * s.d);
      pages->atoms(s, starts, nullptr, atoms, threads, [&](const Source& part, i64 first) {
        if (!all) {
          assign(part, first);
          return;
        }
        Pool::instance().run(2, threads, [&](i64 task, int) {
          if (!task) assign(part, first);
          else
            add_scatter(
                part.n, part.d,
                [&](i64 a, i64 b, double* out) {
                  load_rows(
                      part, b - a, [&](i64 j) { return a + j; }, out);
                },
                pages->gram.data(), threads);
        });
      });
    } else
      assign(select(
                 s, atoms, [&](i64 a) { return rows[a]; }, atom),
             0);
    if (cover) cover->take(ref, atoms, value.data(), chart);
  }
  for (i64 p : pilot) value[p] = -1.0f;
  // Leverage of each atom in two projectors: one intercept per chart, and the
  // remaining variation of squared distance to the pilot. Each has unit total.
  std::vector<i64> count(static_cast<std::size_t>(h), 0);
  std::vector<double> mean(static_cast<std::size_t>(h), 0.0);
  double scatter = 0.0;
  for (i64 i = 0; i < atoms; ++i) {
    if (!(value[i] >= 0.0f)) continue;
    const std::size_t a = chart[i];
    const double x = static_cast<double>(value[i]) * static_cast<double>(value[i]);
    const double delta = x - mean[a];
    ++count[a];
    mean[a] += delta / static_cast<double>(count[a]);
    scatter += delta * (x - mean[a]);
  }
  i64 rank = 0;
  for (i64 c : count) rank += c > 0;
  for (i64 i = 0; i < atoms; ++i) {
    if (value[i] < 0.0f) {
      value[i] = 0.0f;
      continue;
    }
    const std::size_t a = chart[i];
    const double delta = static_cast<double>(value[i]) * static_cast<double>(value[i]) - mean[a];
    double weight = 1.0 / static_cast<double>(rank * count[a]);
    if (scatter > 0.0) weight += delta * delta / scatter;
    value[i] = static_cast<float>(weight);
  }
  // Inclusion odds t * weight with the wanted expected size; mid-quantiles.
  const i64 seats = capacity - h;
  double total = 0.0;
  for (i64 i = 0; i < atoms; ++i) total += static_cast<double>(value[i]);
  double factor = static_cast<double>(seats) / total;
  for (;;) {
    double mass = 0.0, slope = 0.0;
    for (i64 i = 0; i < atoms; ++i) {
      const double odds = factor * static_cast<double>(value[i]);
      const double inverse = 1.0 / (1.0 + odds);
      const double p = odds * inverse;
      mass += p;
      slope += p * inverse;
    }
    if (static_cast<double>(seats) - mass <= std::sqrt(kEps) * static_cast<double>(seats)) break;
    factor += factor * ((static_cast<double>(seats) - mass) / slope);
  }
  double level = 0.0;
  i64 seat = 0;
  for (i64 i = 0; i < atoms && seat < seats; ++i) {
    const double odds = factor * static_cast<double>(value[i]);
    level += odds / (1.0 + odds);
    if (level >= static_cast<double>(seat) + 0.5) chosen[seat++] = i;
  }
  if (seat != seats) throw std::range_error("Lost a quadrature interval to roundoff.");
  std::copy(pilot.begin(), pilot.end(), chosen + seats);
  std::sort(chosen, chosen + capacity);
  if (cover) cover->prepare(chosen, capacity, chart);
}

// Assign every atom to its nearest landmark, then replace each landmark by the
// mean of its members. owner is indexed by input row; masses and mean squared
// radii follow the canonical order of the cells, and so does `place`: the row of
// the matrix that is a cell, or kOwn plus a row of `table`, where the means of
// larger cells go in the caller's units. With `whole` every cell gets a row.
void quadrature(const Source& s, const u32* order, const i64* offsets, i64 atoms, i64 observations, const i64* chosen, i64 capacity, bool whole,
                double* table, u32* place, i64* mass, double* spread, u16* owner, int threads, RowPages* pages = nullptr,
                PilotCover* cover = nullptr) {
  const i64 d = s.d;
  const AtomStarts starts{offsets, pages && pages->runs.present() ? &pages->runs : nullptr};
  auto row = [&](i64 a) { return order[starts ? starts[a] : a]; };
  auto weight = [&](i64 a) { return starts ? (a + 1 < atoms ? starts[a + 1] : observations) - starts[a] : i64{1}; };
  // Membership is accumulated in canonical order, even when the source
  // must be streamed. Each tile is stably counted by destination before
  // continuing the serial mean and distance accumulator for every cell.
  Buffer<u16> cell(atoms);
  Buffer<double> radius(capacity), inner(capacity);
  Buffer<i64> own(capacity), first_atom(capacity), distinct(capacity);
  std::vector<u32> seed, rest, other;
  Buffer<u8> copy;
  // A paged reference is already in canonical storage. Do not also fault
  // thousands of unrelated pages of the original permutation into memory.
  Source ref = pages ? pages->selected(s, starts, chosen, capacity, copy, threads)
                     : select(s, capacity, [&](i64 c) { return row(chosen[c]); }, seed);
  const bool grouped = cover && ref.device && gpu_pays(static_cast<double>(atoms - capacity) * capacity * d);
  Ranking want;
  want.k = 1;
  want.measured = false;
  i64 next = 0;
  auto visit = [&](const Source& part, i64 first) {
    const i64 length = part.n;
    other.clear();
    for (i64 i = first; i < first + length; ++i) {
      if (next < capacity && chosen[next] == i) cell[i] = static_cast<u16>(next++);
      else other.push_back(static_cast<u32>(i));
    }
    if (!other.empty()) {
      Source query = select(
          part, static_cast<i64>(other.size()), [&](i64 p) { return other[p] - first; }, rest);
      if (cover && cover->ready()) cover->assign(ref, query, other.data(), cell.data(), threads, grouped);
      else
        nearest(
            ref, query, &want, 1, threads, [&](int, i64 i, const u32* id, const double*, i64) { cell[other[i]] = static_cast<u16>(id[0]); }, grouped);
    }
    const i64 tasks = std::min<i64>(length, threads);
    Buffer<i64> scratch(tasks * capacity), start(capacity + 1);
    Buffer<u32> member(length);
    Pool::instance().run(tasks, threads, [&](i64 k, int) {
      i64* count = scratch.data() + k * capacity;
      for (i64 p = k * length / tasks; p < (k + 1) * length / tasks; ++p) ++count[cell[first + p]];
    });
    i64 total = 0;
    for (i64 c = 0; c < capacity; ++c) {
      start[c] = total;
      for (i64 k = 0; k < tasks; ++k) {
        i64& at = scratch[k * capacity + c];
        i64 count = at;
        at = total;
        total += count;
      }
    }
    start[capacity] = total;
    Pool::instance().run(tasks, threads, [&](i64 k, int) {
      i64* cursor = scratch.data() + k * capacity;
      for (i64 p = k * length / tasks; p < (k + 1) * length / tasks; ++p) member[cursor[cell[first + p]]++] = static_cast<u32>(p);
    });
    parallel_for(capacity, 64, threads, [&](i64 a, i64 b, int) {
      std::vector<double> batch(static_cast<std::size_t>(kBatch * d));
      for (i64 c = a; c < b; ++c) {
        if (start[c] == start[c + 1]) continue;
        i64 have = own[c];
        double wide = inner[c];
        double* m = table + c * d;
        if (!have) first_atom[c] = first + member[start[c]];
        distinct[c] += start[c + 1] - start[c];
        for (i64 j = start[c]; j < start[c + 1]; j += kBatch) {
          const i64 size = std::min(kBatch, start[c + 1] - j);
          load_rows(
              part, size, [&](i64 p) { return member[j + p]; }, batch.data());
          for (i64 p = 0; p < size; ++p) {
            const double* z = batch.data() + p * d;
            const i64 w = weight(first + member[j + p]), num = have + w;
            if (!have) std::copy_n(z, d, m);
            else {
              const double scale = static_cast<double>(w) / static_cast<double>(num);
              double d2 = 0.0;
              for (i64 h = 0; h < d; ++h) {
                const double delta = z[h] - m[h];
                m[h] += delta * scale;
                d2 += delta * (z[h] - m[h]);
              }
              wide += static_cast<double>(w) * d2;
            }
            have = num;
          }
        }
        own[c] = have;
        inner[c] = wide;
      }
    });
  };
  if (pages) pages->atoms(s, starts, nullptr, atoms, threads, visit);
  else {
    std::vector<u32> ids;
    visit(select(s, atoms, row, ids), 0);
  }
  std::vector<u32> entry(static_cast<std::size_t>(capacity));
  u32 slots = 0;
  for (i64 c = 0; c < capacity; ++c) {
    // Compact means in place. A table slot is never to the right of its
    // landmark, so no live mean can be overwritten by an earlier one.
    double* m = table + c * d;
    inner[c] /= static_cast<double>(own[c]);
    radius[c] = squared_norm(m, d);
    const u32 first = distinct[c] == 1 ? row(first_atom[c]) : 0;
    if (!whole && distinct[c] == 1) {
      entry[c] = s.index ? s.index[first] : first;
      continue;
    }
    double* out = table + static_cast<i64>(slots) * d;
    entry[c] = kOwn | slots++;
    if (distinct[c] == 1) load_raw(s, first, out);
    else
      for (i64 k = 0; k < d; ++k) out[k] = s.origin[k] + s.unit * (m[k] + s.mean[k]);
  }
  std::vector<u32> rank(static_cast<std::size_t>(capacity));
  std::iota(rank.begin(), rank.end(), 0u);
  std::vector<double> left(static_cast<std::size_t>(d)), right(static_cast<std::size_t>(d));
  auto read = [&](u32 c, std::vector<double>& out) {
    const u32 from = entry[c];
    if (from & kOwn) std::copy_n(table + static_cast<i64>(from ^ kOwn) * d, d, out.begin());
    else load_raw(s, row(first_atom[c]), out.data());
  };
  std::sort(rank.begin(), rank.end(), [&](u32 i, u32 j) {
    if (radius[i] != radius[j]) return radius[i] < radius[j];
    read(i, left);
    read(j, right);
    return left < right || (left == right && i < j);
  });
  std::vector<u16> position(static_cast<std::size_t>(capacity));
  for (i64 c = 0; c < capacity; ++c) {
    const u32 from = rank[static_cast<std::size_t>(c)];
    position[from] = static_cast<u16>(c);
    place[c] = entry[from];
    mass[c] = own[from];
    spread[c] = inner[from];
  }
  const bool separate = pages && pages->separate();
  if (separate) pages->release();
  const i64 window = separate ? RowPages::kBytes / sizeof(u32) : observations;
  for (i64 first = 0; first < observations; first += window) {
    const i64 length = std::min(window, observations - first);
    parallel_for(length, 1 << 16, threads, [&](i64 a, i64 b, int) {
      const i64 end = first + b;
      i64 t = first + a, i = starts.atom(t, atoms);
      while (t < end) {
        const u16 c = position[cell[i]];
        const i64 finish = starts ? (i + 1 == atoms ? end : std::min(end, starts[i + 1])) : t + 1;
        while (t < finish) owner[order[t++]] = c;
        ++i;
      }
    });
    if (separate) RowPages::retire(order + first, length * sizeof(u32));
  }
}

// Count-weighted sums of the rows of every group, each in row order.
inline void group_sums(const Source& s, const i32* label, const i64* count, i64 k, double* sums, double* mass, int threads) {
  const i64 d = s.d;
  constexpr i64 kPiece = 1024;
  const Members members(label, s.n, static_cast<i32>(k));
  std::fill(sums, sums + k * d, 0.0);
  Pool::instance().run(k, threads, [&](i64 g, int) {
    const i32* item = members.begin(static_cast<i32>(g));
    const i64 size = members.size(static_cast<i32>(g)), pieces = (size + kPiece - 1) / kPiece;
    std::vector<double> part(static_cast<std::size_t>(pieces * d), 0.0);
    parallel_for(size, kPiece, threads, [&](i64 lo, i64 hi, int) {
      std::vector<double> x(static_cast<std::size_t>(d));
      double* out = part.data() + lo / kPiece * d;
      for (i64 t = lo; t < hi; ++t) {
        load_normalized(s, item[t], x.data());
        const double w = static_cast<double>(count[item[t]]);
        for (i64 h = 0; h < d; ++h) out[h] += x[static_cast<std::size_t>(h)] * w;
      }
    });
    mass[g] = 0.0;
    for (i64 t = 0; t < size; ++t) mass[g] += static_cast<double>(count[item[t]]);
    for (i64 p = 0; p < pieces; ++p) {
      for (i64 h = 0; h < d; ++h) sums[g * d + h] += part[static_cast<std::size_t>(p * d + h)];
    }
  });
}

}  // namespace fissure
