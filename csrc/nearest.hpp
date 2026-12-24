// Exact neighbour searches through a certified single-precision filter.
//
// score(i, j) = x_i . y_j - (|y_j|^2 + spread_j) / 2 orders references like the
// negative squared distance. A packed binary32 product evaluates the scores.
// Its distance from the binary64 score that decides is at most
// A_p |x_i| + B_p + C_i for a panel p of references, so a certified bar exists
// that no neighbour can miss. Survivors are measured in binary64 and ordered by
// (distance, id). The filter only discards; it never decides.
//
// A few leading coordinates carry most of the length of a row. A spatial order
// in them fills panels with similar rows; queries meet the panels nearest first
// and leave out every panel whose ball lies beyond their bar. What the other
// coordinates add to a product is at most the product of the two remaining
// lengths, so a tile that cannot reach the bar even then is dropped before its
// full product.
#pragma once
#include "frame.hpp"

namespace fissure {

constexpr int kRefs = 2 * kLanes;                                 // references per panel
constexpr int kRows = kLanes == 16 ? 14 : (kLanes == 8 ? 6 : 8);  // queries per micro tile
constexpr i64 kDepth = 384;                                       // features per pass (L1)
constexpr i64 kSweepBytes = i64{1} << 18;                         // references per sweep (L2)
constexpr i64 kTileBytes = i64{1} << 25;                          // packed references held at once
constexpr i64 kGroups = 16;                                       // micro tiles per task
constexpr i64 kQueryRows = kGroups * kRows;                       // queries per task
constexpr i64 kCheck = 4;                                         // cost of a test in features
constexpr i64 kEarly = 2;                                         // batches after which the bars hardly move
constexpr i64 kFold = 2;                                          // panels per leaf of the spatial order
static_assert(kGroups == 16);

struct Ranking {
  i64 k = 0;
  const double* ref_spread = nullptr;    // added to the squared distance of each reference
  const double* query_spread = nullptr;  // and of each query; null means zero
  bool measured = true;                  // whether the distances are wanted, not only the references
};

namespace detail {

// Unsigned keys whose ascending order is: best score first, then lowest id.
inline u32 score_key(float score) {
  u32 b;
  std::memcpy(&b, &score, 4);
  return (b >> 31) ? b : (~b & 0x7fffffffu);
}
inline u64 make_key(float score, u32 id) { return (static_cast<u64>(score_key(score)) << 32) | id; }
inline float key_score(u64 key) {
  u32 b = static_cast<u32>(key >> 32);
  b = (b >> 31) ? b : (~b & 0x7fffffffu);
  float s;
  std::memcpy(&s, &b, 4);
  return s;
}

inline void products(const float* q, const float* ref, i64 depth, vfloat (&acc)[kRows][2]) {
  for (i64 h = 0; h < depth; ++h) {
    const vfloat r0 = vload(ref + h * kRefs);
    const vfloat r1 = vload(ref + h * kRefs + kLanes);
#pragma GCC unroll 16
    for (int r = 0; r < kRows; ++r) {
      const vfloat v = vset(q[h * kRows + r]);
      acc[r][0] = vfma(v, r0, acc[r][0]);
      acc[r][1] = vfma(v, r1, acc[r][1]);
    }
  }
}

struct Queries {
  Gauge gauge;
  Buffer<double> rows, along;
  Buffer<float> packed, lead, partial, value;
  std::vector<u32> alive;         // micro tiles that have to visit a panel, one bit each
  std::vector<u32> todo;          // panels in the order in which they are met
  std::vector<u64> key;
  Buffer<float> gap, mean;        // to every panel: bound of the distance, mean squared distance
  std::vector<float> spot;        // centre of all queries, then of every micro tile, by coordinate
  Balls ball;                     // of every micro tile
  float wide = 0.0f;              // radius of the block
  float width[kGroups];           // and of the micro tiles
  double square[kQueryRows];      // squared length
  alignas(64) float least[2][kQueryRows];  // certified bar of every row
  float rest[kQueryRows];         // length outside the leading coordinates
  float norm[kGroups];            // largest length in a micro tile
  float fine[2][kGroups];         // largest error of a binary64 distance
  double own[2][kQueryRows];      // squared length and spread
  u32 index[kQueryRows];          // rows of the query table
  i64 lo = 0, hi = 0;             // positions
  i64 met = 0, kept = 0, turn = 0;  // what early tests achieved lately
  i64 visited = 0;                // micro tiles whose full product was formed
  bool finite = true;             // inside the range of the filter
};

}  // namespace detail

// Packed references and the blocked product; subclasses judge the survivors.
class Filter {
 public:
  // The two tables may be the same object; they share a location and a unit.
  Filter(const Source& ref, const Source& query, const Ranking* want, int wants, int threads)
      : ref_(ref), query_(query), same_(&ref == &query), wants_(wants), threads_(std::max(1, threads)) {
    std::copy_n(want, wants, want_);
    const i64 d = ref.d;
    panels_ = (ref.n + kRefs - 1) / kRefs;
    per_tile_ = std::min(panels_, std::max<i64>(1, kTileBytes / std::max<i64>(1, d * kRefs * 4)));
    tiles_ = (panels_ + per_tile_ - 1) / per_tile_;
    blocks_ = (query.n + kQueryRows - 1) / kQueryRows;
    step_ = std::max<i64>(1, kSweepBytes / (std::min(d, kDepth) * kRefs * 4));
    if (ref.n >= 4096) arrange();  // below that the products are cheaper than the order
    pack_.reset(per_tile_ * d * kRefs);
    slope_.reset(per_tile_);
    for (int w = 0; w < wants; ++w) {
      bias_[w].reset(per_tile_ * kRefs);
      base_[w].reset(per_tile_);
    }
    if (q_) {
      lead_.reset(per_tile_ * q_ * kRefs);
      rest_.reset(per_tile_ * kRefs);
    }
  }

 protected:
  void arrange() {
    const i64 d = ref_.d;
    const i64 q = std::min({d, Balls::kMost, (static_cast<i64>(2.0 * std::sqrt(static_cast<double>(d))) + 15) / 16 * 16});
    directions_ = std::make_unique<Directions>(ref_, q, threads_);
    q_ = directions_->count();
    if (!q_) return;
    leads_ = directions_->all(ref_, threads_);
    Layout layout(leads_, ref_.n, kFold * kRefs, threads_);
    if (!same_) {
      std::vector<u32> run(static_cast<std::size_t>(query_.n));
      directions_->each(query_, threads_, [&](i64 first, i64 count, const float* value, const float* rest) {
        for (i64 i = 0; i < count; ++i) run[static_cast<std::size_t>(first + i)] = kFold * layout.send(value + i * q_, rest[i]);
      });
      std::vector<i64> at(static_cast<std::size_t>(panels_) + 1, 0);
      for (u32 r : run) ++at[r + 1u];
      for (std::size_t p = 1; p < at.size(); ++p) at[p] += at[p - 1];
      query_order_.resize(run.size());
      home_.resize(static_cast<std::size_t>(blocks_));
      for (std::size_t i = 0; i < run.size(); ++i) query_order_[static_cast<std::size_t>(at[run[i]]++)] = static_cast<u32>(i);
      for (i64 b = 0; b < blocks_; ++b) {
        home_[static_cast<std::size_t>(b)] = run[query_order_[static_cast<std::size_t>(std::min(query_.n - 1, b * kQueryRows + kQueryRows / 2))]];
      }
    }
    order_ = std::move(layout.order);
    balls_ = Balls(panels_, q_);
    parallel_for(panels_, 64, threads_, [&](i64 a, i64 b, int) {
      for (i64 p = a; p < b; ++p) {
        const u32* row = order_.data() + p * kRefs;
        balls_.fit(p, std::min<i64>(kRefs, ref_.n - p * kRefs), [&](i64 t) { return leads_.value.data() + static_cast<i64>(row[t]) * q_; },
                   [&](i64 t) { return leads_.rest[row[t]]; });
      }
    });
  }

  // Back to the order of the caller.
  void as_given() {
    q_ = 0;
    directions_.reset();
    leads_ = Leads{};
    balls_ = Balls{};
    order_.clear();
    query_order_.clear();
    home_.clear();
  }

  u32 reference(i64 position) const { return order_.empty() ? static_cast<u32>(position) : order_[static_cast<std::size_t>(position)]; }
  u32 asked(i64 position) const {
    if (!query_order_.empty()) return query_order_[static_cast<std::size_t>(position)];
    return same_ ? reference(position) : static_cast<u32>(position);
  }
  i64 home(i64 block) const {
    if (!home_.empty()) return home_[static_cast<std::size_t>(block)];
    return same_ ? std::min(panels_ - 1, (block * kQueryRows + kQueryRows / 2) / kRefs) : 0;
  }

  // |computed score - exact score| <= slope_p |x_i| + base_p. Inputs, products,
  // sums and the bias each contribute at most (d + 4) half-units; doubled.
  // A binary64 distance is off by (d + 4) units of itself, at most
  // 2 (|x|^2 + |y|^2) and the spreads; base_p has room for the part of y.
  void pack_references(i64 tile) {
    first_ = tile * per_tile_;
    count_ = std::min(per_tile_, panels_ - first_);
    const i64 d = ref_.d;
    constexpr double u = 1.0 / (1 << 24);
    const double steps = static_cast<double>(d + 4);
    parallel_for(count_, std::max<i64>(1, (i64{1} << 15) / (d * kRefs)), threads_, [&](i64 a, i64 b, int) {
      std::vector<double> x(static_cast<std::size_t>(d));
      for (i64 p = a; p < b; ++p) {
        float* out = pack_.data() + p * d * kRefs;
        double top = 0.0, half[2] = {0.0, 0.0};
        for (i64 c = 0; c < kRefs; ++c) {
          const i64 at = (first_ + p) * kRefs + c;
          if (at >= ref_.n) {
            for (i64 h = 0; h < d; ++h) out[h * kRefs + c] = 0.0f;
            for (i64 h = 0; h < q_; ++h) lead_[(p * q_ + h) * kRefs + c] = 0.0f;
            if (q_) rest_[p * kRefs + c] = 0.0f;
            for (int w = 0; w < wants_; ++w) bias_[w][p * kRefs + c] = std::numeric_limits<float>::infinity();
            continue;
          }
          const u32 j = reference(at);
          load_normalized(ref_, j, x.data());
          for (i64 h = 0; h < d; ++h) out[h * kRefs + c] = static_cast<float>(x[static_cast<std::size_t>(h)]);
          for (i64 h = 0; h < q_; ++h) lead_[(p * q_ + h) * kRefs + c] = leads_.value[static_cast<i64>(j) * q_ + h];
          if (q_) rest_[p * kRefs + c] = leads_.rest[j];
          const double square = squared_norm(x.data(), d);
          top = std::max(top, square);
          for (int w = 0; w < wants_; ++w) {
            const double v = 0.5 * (square + (want_[w].ref_spread ? want_[w].ref_spread[j] : 0.0));
            half[w] = std::max(half[w], v);
            bias_[w][p * kRefs + c] = static_cast<float>(v);
          }
        }
        slope_[p] = static_cast<float>(2.0 * u * steps * std::sqrt(top) + kFloatMin);
        for (int w = 0; w < wants_; ++w) base_[w][p] = static_cast<float>(4.0 * u * half[w] + steps * kFloatMin);
      }
    });
  }

  void load_queries(i64 block, detail::Queries& s) const {
    const i64 d = ref_.d;
    if (!s.packed.size()) {
      s.gauge = Gauge(query_, ref_);
      s.rows.reset(kRows * d);
      s.packed.reset(kQueryRows * d);
      s.alive.resize(static_cast<std::size_t>(step_));
      s.todo.resize(static_cast<std::size_t>(per_tile_));
      s.key.resize(static_cast<std::size_t>(per_tile_));
      if (d > kDepth) s.partial.reset(kQueryRows * step_ * kRefs);
      if (q_) {
        s.along.reset(kRows * q_);
        s.value.reset(kRows * q_);
        s.lead.reset(kQueryRows * q_);
        s.gap.reset(per_tile_ + 2 * kLanes);
        s.mean.reset(per_tile_ + 2 * kLanes);
        s.spot.resize(static_cast<std::size_t>((q_ + 1) * (kGroups + 1)));
        s.ball = Balls(kGroups, q_);
      }
    }
    s.lo = block * kQueryRows;
    s.hi = std::min(query_.n, s.lo + kQueryRows);
    s.finite = true;
    for (i64 g = 0; g * kRows < s.hi - s.lo; ++g) {
      const i64 have = std::min<i64>(kRows, s.hi - s.lo - g * kRows);
      if (have < kRows) s.rows.fill(0.0);
      if (q_ && have < kRows) s.value.fill(0.0f);
      double norm = 0.0, own[2] = {0.0, 0.0};
      for (i64 r = 0; r < have; ++r) {
        const i64 row = g * kRows + r;
        const u32 i = s.index[row] = asked(s.lo + row);
        load_normalized(query_, i, s.rows.data() + r * d);
        const double square = squared_norm(s.rows.data() + r * d, d);
        norm = std::max(norm, square);
        s.square[row] = square;
        for (int w = 0; w < wants_; ++w) {
          s.own[w][row] = square + (want_[w].query_spread ? want_[w].query_spread[i] : 0.0);
          own[w] = std::max(own[w], s.own[w][row]);
        }
      }
      s.norm[g] = detail::round_up(std::sqrt(norm));
      for (int w = 0; w < wants_; ++w) {
        s.fine[w][g] = detail::round_up(2.0 * kEps * static_cast<double>(d + 4) * own[w]);
        s.finite = s.finite && own[w] < 1e30;
      }
      float* out = s.packed.data() + g * kRows * d;
      for (i64 r = 0; r < kRows; ++r) {
        const double* x = s.rows.data() + r * d;
        for (i64 h = 0; h < d; ++h) out[h * kRows + r] = static_cast<float>(x[h]);
      }
      if (!q_) continue;
      if (same_) {
        for (i64 r = 0; r < have; ++r) {
          const i64 i = s.index[g * kRows + r];
          std::copy_n(leads_.value.data() + i * q_, q_, s.value.data() + r * q_);
          s.rest[g * kRows + r] = leads_.rest[i];
        }
      } else {
        directions_->project(s.rows.data(), have, s.along.data(), s.value.data(), s.rest + g * kRows);
      }
      float* lead = s.lead.data() + g * kRows * q_;
      for (i64 r = 0; r < kRows; ++r) {
        for (i64 h = 0; h < q_; ++h) lead[h * kRows + r] = s.value[r * q_ + h];
      }
      s.ball.fit(g, have, [&](i64 t) { return s.value.data() + t * q_; }, [&](i64 t) { return s.rest[g * kRows + t]; });
    }
    if (!q_) return;
    // The ball of the block holds those of its micro tiles.
    const i64 groups = (s.hi - s.lo + kRows - 1) / kRows, axes = q_ + 1;
    float *all = s.spot.data(), *each = all + axes;
    for (i64 h = 0; h < axes; ++h) {
      double sum = 0.0;
      for (i64 g = 0; g < kGroups; ++g) {
        each[h * kGroups + g] = s.ball.centre(std::min(g, groups - 1))[h];
        if (g < groups) sum += each[h * kGroups + g];
      }
      all[h] = static_cast<float>(sum / static_cast<double>(groups));
    }
    double wide = 0.0;
    for (i64 g = 0; g < kGroups; ++g) {
      s.width[g] = s.ball.radius(std::min(g, groups - 1));
      double d2 = 0.0;
      for (i64 h = 0; h < axes; ++h) {
        const double e = static_cast<double>(each[h * kGroups + g]) - all[h];
        d2 += e * e;
      }
      wide = std::max(wide, std::sqrt(d2) * (1.0 + Balls::kLoose) + s.width[g]);
    }
    s.wide = detail::round_up(wide);
  }

  // No computed score of micro tile g against panel p is further off.
  float radius(int w, i64 g, i64 p, const detail::Queries& s) const {
    return (slope_[p] * s.norm[g] + base_[w][p] + s.fine[w][g]) * 1.001f;
  }

  // Distances within which every micro tile still looks for references.
  void limits(const detail::Queries& s, i64 rows, float* limit) const {
    for (i64 g = 0; g < kGroups; ++g) {
      double most = 0.0;
      for (i64 r = g * kRows; r < std::min(rows, (g + 1) * kRows); ++r) {
        for (int w = 0; w < wants_; ++w) most = std::max(most, s.square[r] - 2.0 * s.least[w][r] + 4.0 * s.fine[w][g]);
      }
      limit[g] = detail::round_up(std::sqrt(most) * (1.0 + Balls::kLoose));
    }
  }

  // Micro tiles whose ball comes within their limit of that of a panel.
  u32 near(const detail::Queries& s, const float* limit, i64 panel) const {
    constexpr int kParts = kGroups / kLanes;
    const float *c = balls_.centre(panel), *each = s.spot.data() + q_ + 1;
    vfloat acc[kParts] = {};
    for (i64 h = 0; h <= q_; ++h) {
      const vfloat v = vset(c[h]);
      for (int k = 0; k < kParts; ++k) {
        const vfloat e = vload(each + h * kGroups + k * kLanes) - v;
        acc[k] = vfma(e, e, acc[k]);
      }
    }
    const vfloat radius = vset(balls_.radius(panel)), loose = vset(static_cast<float>(1.0 + 3.0 * Balls::kLoose));
    u32 out = 0;
    for (int k = 0; k < kParts; ++k) {
      const vfloat reach = (vload(limit + k * kLanes) + vload(s.width + k * kLanes) + radius) * loose;
      out |= vmask_ge(reach * reach, acc[k]) << (k * kLanes);
    }
    return out;
  }

  // Those micro tiles of `alive` that the leading coordinates of panel p leave
  // a chance.
  u32 select(const detail::Queries& s, i64 rows, i64 p, u32 alive) const {
    const vfloat t0 = vload(rest_.data() + p * kRefs), t1 = vload(rest_.data() + p * kRefs + kLanes);
    for (u32 left = alive; left; left &= left - 1) {
      const i64 g = __builtin_ctz(left), have = std::min<i64>(kRows, rows - g * kRows);
      vfloat acc[kRows][2] = {};
      detail::products(s.lead.data() + g * kRows * q_, lead_.data() + p * q_ * kRefs, q_, acc);
      for (i64 r = 0; r < have; ++r) {
        const vfloat t = vset(s.rest[g * kRows + r]);
        acc[r][0] = vfma(t, t0, acc[r][0]);
        acc[r][1] = vfma(t, t1, acc[r][1]);
      }
      u32 any = 0;
      for (int w = 0; w < wants_; ++w) any |= reach(acc, w, g, have, p, s);
      if (!any) alive ^= left & -left;
    }
    return alive;
  }

  // Columns of panel p in which some row of micro tile g reaches its bar.
  u32 reach(const vfloat (&acc)[kRows][2], int w, i64 g, i64 rows, i64 p, const detail::Queries& s) const {
    const float* least = s.least[w] + g * kRows;
    const vfloat wide = vset(radius(w, g, p, s) * 1.0001f);
    vfloat m0 = vset(-kFloatMax), m1 = m0;
    for (i64 r = 0; r < rows; ++r) {
      const vfloat bar = vset(least[r]) - wide;
      m0 = vmax(m0, acc[r][0] - bar);
      m1 = vmax(m1, acc[r][1] - bar);
    }
    // The two subtractions round once each; both are far below the radius.
    return vmask_ge(m0, vload(bias_[w].data() + p * kRefs)) | (vmask_ge(m1, vload(bias_[w].data() + p * kRefs + kLanes)) << kLanes);
  }

  // hit(want, row, scores, mask, first position, error radius) for rows over
  // their bar; tighten() may raise the bars between two batches of panels.
  // Which panels are left out, and when, never changes the result.
  template <class Hit, class Tighten>
  void scan(detail::Queries& s, i64 most, Hit&& hit, Tighten&& tighten) const {
    const i64 rows = s.hi - s.lo;
    const u32 all = static_cast<u32>((u64{1} << ((rows + kRows - 1) / kRows)) - 1);
    u32* todo = s.todo.data();
    std::iota(todo, todo + count_, 0u);
    if (!q_) {
      for (i64 p = 0; p < count_; p += step_) {
        const i64 batch = std::min(step_, count_ - p);
        std::fill_n(s.alive.data(), batch, all);
        visit(s, rows, todo + p, batch, hit);
      }
      return;
    }
    const i64 skew = first_ % kLanes;
    balls_.gaps(s.spot.data(), first_ - skew, first_ + count_, s.gap.data(), s.mean.data());
    const float *gap = s.gap.data() + skew, *mean = s.mean.data() + skew;
    alignas(64) float limit[kGroups];
    i64 left = count_;
    // Panels whose rows are nearest on average come first: near ones and, in
    // data without structure, those of central rows. That lifts the bars soon.
    // The first batch fills every list twice; its bars exclude most of the rest.
    for (i64 round = 0, batch = std::min(step_, 2 * most / kRefs + 2); left; ++round, batch = step_) {
      limits(s, rows, limit);
      if (round <= kEarly) {
        const float reach = (*std::max_element(limit, limit + kGroups) + s.wide) * static_cast<float>(1.0 + Balls::kLoose);
        left = std::remove_if(todo, todo + left, [&](u32 p) { return gap[p] > reach; }) - todo;
        if (round < 2 && left > 1) {
          u64* key = s.key.data();
          for (i64 e = 0; e < left; ++e) key[e] = detail::make_key(-mean[todo[e]], todo[e]);
          if (round) {
            std::sort(key, key + left);
          } else if (batch < left) {
            std::nth_element(key, key + batch, key + left);
          }
          for (i64 e = 0; e < left; ++e) todo[e] = static_cast<u32>(key[e]);
        }
      }
      batch = std::min(batch, left);
      u32* alive = s.alive.data();
      i64 kept = 0;
      // The product of leading coordinates is worth its cost only while it
      // drops enough tiles; look again now and then.
      const bool test = round >= kEarly && q_ + kCheck < ref_.d && (s.turn++ % 16 == 0 || s.kept * (ref_.d + kCheck) <= s.met * (ref_.d - q_));
      for (i64 e = 0; e < batch; ++e) {
        const u32 p = todo[e];
        u32 a = near(s, limit, first_ + p) & all;
        if (a && test) {
          s.met += __builtin_popcount(a);
          a = select(s, rows, p, a);
          s.kept += __builtin_popcount(a);
        }
        todo[kept] = p;
        alive[kept] = a;
        kept += a != 0;
      }
      if (s.met > i64{1} << 14) {
        s.met /= 2;
        s.kept /= 2;
      }
      visit(s, rows, todo, kept, hit);
      todo += batch;
      left -= batch;
      if (left && round < kEarly) tighten();
    }
  }

  // The full products of listed panels with their micro tiles; a panel stays in
  // the first cache while all of them meet it.
  template <class Hit>
  void visit(detail::Queries& s, i64 rows, const u32* panel, i64 count, Hit&& hit) const {
    const i64 d = ref_.d;
    for (i64 e = 0; e < count; ++e) s.visited += __builtin_popcount(s.alive[static_cast<std::size_t>(e)]);
    for (i64 h0 = 0; h0 < d; h0 += kDepth) {
      const i64 depth = std::min(kDepth, d - h0);
      const bool last = h0 + depth == d;
      for (i64 e = 0; e < count; ++e) {
        const i64 p = panel[e];
        const float* values = pack_.data() + p * d * kRefs + h0 * kRefs;
        if (e + 1 < count) {  // panels are met out of order
          const char* next = reinterpret_cast<const char*>(pack_.data() + panel[e + 1] * d * kRefs + h0 * kRefs);
          for (i64 b = 0; b < std::min<i64>(depth * kRefs * 4, 4096); b += 64) __builtin_prefetch(next + b, 0, 2);
        }
        for (u32 left = s.alive[static_cast<std::size_t>(e)]; left; left &= left - 1) {
          const i64 g = __builtin_ctz(left);
          float* part = s.partial.data() + (e * kGroups + g) * kRows * kRefs;
          vfloat acc[kRows][2] = {};
          if (h0) {
            for (int r = 0; r < kRows; ++r) {
              acc[r][0] = vload(part + r * kRefs);
              acc[r][1] = vload(part + r * kRefs + kLanes);
            }
          }
          detail::products(s.packed.data() + g * kRows * d + h0 * kRows, values, depth, acc);
          if (last) {
            judge(s, acc, g, std::min<i64>(kRows, rows - g * kRows), p, hit);
            continue;
          }
          for (int r = 0; r < kRows; ++r) {
            vstore(part + r * kRefs, acc[r][0]);
            vstore(part + r * kRefs + kLanes, acc[r][1]);
          }
        }
      }
    }
  }

  template <class Hit>
  void judge(detail::Queries& s, const vfloat (&acc)[kRows][2], i64 g, i64 rows, i64 p, Hit&& hit) const {
    for (int w = 0; w < wants_; ++w) {
      if (!reach(acc, w, g, rows, p, s)) continue;
      const float wide = radius(w, g, p, s);
      const vfloat b0 = vload(bias_[w].data() + p * kRefs), b1 = vload(bias_[w].data() + p * kRefs + kLanes);
      for (i64 r = 0; r < rows; ++r) {
        const i64 row = g * kRows + r;
        const vfloat bar = vset(s.least[w][row] - wide * 1.0001f);
        const vfloat s0 = acc[r][0] - b0, s1 = acc[r][1] - b1;
        const u32 mask = vmask_ge(s0, bar) | (vmask_ge(s1, bar) << kLanes);
        if (!mask) continue;
        alignas(64) float score[kRefs];
        vstore(score, s0);
        vstore(score + kLanes, s1);
        hit(w, row, score, mask, (first_ + p) * kRefs, wide);
      }
    }
  }

  // Squared distances from query row r to listed references, spreads included.
  template <class Id, class Out>
  void measure(int w, detail::Queries& s, i64 r, i64 count, Id&& id, Out&& out) const {
    const double* rs = want_[w].ref_spread;
    const double qs = want_[w].query_spread ? want_[w].query_spread[s.index[r]] : 0.0;
    s.gauge.stand(s.index[r]);
    for (i64 p = 0; p < count; ++p) {
      if (p + 8 < count) s.gauge.expect(id(p + 8));
      const u32 j = id(p);
      out(p, s.gauge(j) + (rs ? qs + rs[j] : qs));
    }
  }

  const Source& ref_;
  const Source& query_;
  bool same_;
  int wants_;
  int threads_;
  Ranking want_[2];
  i64 panels_ = 0, per_tile_ = 0, tiles_ = 0, blocks_ = 0, step_ = 0;
  i64 first_ = 0, count_ = 0;
  i64 q_ = 0;                              // leading coordinates; zero: no early tests
  std::unique_ptr<Directions> directions_;
  Leads leads_;
  std::vector<u32> order_, query_order_;   // rows at every position; empty: as given
  std::vector<u32> home_;                  // panel where each query block belongs
  Balls balls_;                            // of the reference panels
  Buffer<float> pack_, lead_, rest_, bias_[2], slope_, base_[2];
};

// The k nearest references of every query, for one or two rankings at once.
// A table searched against itself leaves every row out of its own list.
class Nearest : public Filter {
 public:
  Nearest(const Source& ref, const Source& query, const Ranking* want, int wants, int threads)
      : Filter(ref, query, want, wants, threads) {
    for (int w = 0; w < wants; ++w) {
      cap_[w] = 4 * want[w].k + 8 * kRefs;
      hold_[w] = want[w].k + std::max<i64>(16, want[w].k / 4);
    }
  }

  // sink(want, query row, ids, squared distances, count), once per query row.
  // Every query meets the tile where it belongs first.
  template <class Sink>
  void run(Sink&& sink) {
    std::vector<Scratch> scratch(static_cast<std::size_t>(threads_));
    if (q_ && tiles_ == 1 && !pays(scratch)) as_given();
    if (tiles_ > 1) {  // lists outlive a reference tile only if there are several
      for (int w = 0; w < wants_; ++w) {
        held_[w].reset(query_.n * hold_[w]);
        state_[w].reset(query_.n);
      }
    }
    std::vector<i64> met(static_cast<std::size_t>(blocks_), 0), todo;
    for (i64 t = 0; t < (tiles_ > 1 ? 2 * tiles_ : 1); ++t) {
      const i64 tile = t % tiles_;
      todo.clear();
      for (i64 b = 0; b < blocks_; ++b) {
        if ((home(b) / per_tile_ == tile) == (t < tiles_)) todo.push_back(b);
      }
      if (todo.empty()) continue;
      pack_references(tile);
      Pool::instance().run(static_cast<i64>(todo.size()), threads_, [&](i64 e, int slot) {
        const i64 b = todo[static_cast<std::size_t>(e)];
        i64& seen = met[static_cast<std::size_t>(b)];
        Scratch& s = scratch[static_cast<std::size_t>(slot)];
        meet(b, s, seen > 0);
        const bool done = ++seen == tiles_;
        for (int w = 0; w < wants_; ++w) {
          for (i64 r = 0; r < s.q.hi - s.q.lo; ++r) {
            const i64 i = s.q.lo + r;
            if (done) {
              const i64 found = settle(w, r, s);
              sink(w, static_cast<i64>(s.q.index[r]), s.id.data(), s.dist.data(), found);
              continue;
            }
            List& l = s.list[w][static_cast<std::size_t>(r)];
            if (s.q.finite) trim(w, r, s);
            if (l.count > hold_[w]) settle(w, r, s);
            std::copy_n(l.key, l.count, held_[w].data() + i * hold_[w]);
            state_[w][i] = Held{static_cast<i32>(l.count), s.q.least[w][r], l.wide};
          }
        }
      });
    }
  }

 private:
  struct List {
    u64* key = nullptr;     // certified lower scores with their ids
    i64 count = 0;
    i64 trimmed = 0;        // count after the last trim
    float wide = 0.0f;      // no key is more than twice this below its true score
  };
  struct Held {
    i32 count;
    float bar, wide;
  };
  struct Scratch {
    detail::Queries q;
    Buffer<u64> keys[2];
    std::vector<List> list[2];
    std::vector<double> dist;
    std::vector<u32> id;
    std::vector<std::pair<double, u32>> exact;
    void prepare(const Nearest& o) {
      if (!id.empty()) return;
      i64 most = 0;
      for (int w = 0; w < o.wants_; ++w) {
        keys[w].reset(kQueryRows * o.cap_[w]);
        list[w].resize(static_cast<std::size_t>(kQueryRows));
        for (i64 r = 0; r < kQueryRows; ++r) list[w][static_cast<std::size_t>(r)].key = keys[w].data() + r * o.cap_[w];
        most = std::max(most, o.cap_[w]);
      }
      id.resize(static_cast<std::size_t>(most));
      dist.resize(static_cast<std::size_t>(most));
      exact.reserve(static_cast<std::size_t>(most));
    }
  };

  // Lists of one block of queries after the packed tile.
  void meet(i64 b, Scratch& s, bool resume) const {
    s.prepare(*this);
    load_queries(b, s.q);
    const i64 rows = s.q.hi - s.q.lo;
    for (int w = 0; w < wants_; ++w) {
      for (i64 r = 0; r < rows; ++r) {
        List& l = s.list[w][static_cast<std::size_t>(r)];
        l.count = l.trimmed = 0;
        l.wide = 0.0f;
        s.q.least[w][r] = -kFloatMax;
        if (!resume) continue;
        const Held& h = state_[w][s.q.lo + r];
        std::copy_n(held_[w].data() + (s.q.lo + r) * hold_[w], h.count, l.key);
        l.count = h.count;
        l.wide = h.wide;
        s.q.least[w][r] = h.bar;
      }
    }
    if (!s.q.finite) return every(s);
    scan(s.q, std::max(want_[0].k, want_[wants_ - 1].k),
         [&](int w, i64 r, const float* score, u32 mask, i64 base, float wide) { push(w, r, score, mask, base, wide, s); },
         [&] {
           for (int w = 0; w < wants_; ++w) {
             for (i64 r = 0; r < rows; ++r) {
               const List& l = s.list[w][static_cast<std::size_t>(r)];
               if (l.count >= l.trimmed + std::max<i64>(1, want_[w].k / 2)) trim(w, r, s);
             }
           }
         });
  }

  // Whether the spatial order spares enough products to pay for itself; a few
  // blocks tell. The answer changes the running time, never the result.
  bool pays(std::vector<Scratch>& scratch) {
    constexpr i64 kTries = 8;
    if (blocks_ <= 4 * kTries) return true;
    pack_references(0);
    std::atomic<i64> visited{0};
    Pool::instance().run(kTries, threads_, [&](i64 t, int slot) {
      Scratch& s = scratch[static_cast<std::size_t>(slot)];
      s.prepare(*this);
      s.q.visited = 0;
      meet((2 * t + 1) * blocks_ / (2 * kTries), s, false);
      visited += s.q.visited;
    });
    return 8 * visited.load() < 7 * kTries * kGroups * panels_;
  }

  void push(int w, i64 r, const float* score, u32 mask, i64 base, float wide, Scratch& s) const {
    List& l = s.list[w][static_cast<std::size_t>(r)];
    if (l.count + kRefs > cap_[w]) {
      trim(w, r, s);
      if (l.count > (cap_[w] + want_[w].k) / 2) settle(w, r, s);
    }
    const u32 self = same_ ? s.q.index[r] : 0xffffffffu;
    l.wide = std::max(l.wide, wide);
    // Lower scores, one more unit in the last place down than rounding asks.
    alignas(64) u32 key[kRefs];
    for (int c = 0; c < kRefs; ++c) {
      const float v = score[c] - wide;
      key[c] = detail::score_key(v - (std::fabs(v) * kFloatEps + kFloatMin));
    }
    u64* out = l.key + l.count;
    while (mask) {
      const int c = __builtin_ctz(mask);
      mask &= mask - 1;
      const u32 id = reference(base + c);
      *out = (static_cast<u64>(key[c]) << 32) | id;
      out += id != self;
    }
    l.count = out - l.key;
  }

  // Drop scores that can no longer be among the k best. The bar is a score that
  // at least k entries reach, found by counting: at most a few more do.
  void trim(int w, i64 r, Scratch& s) const {
    List& l = s.list[w][static_cast<std::size_t>(r)];
    float& bar = s.q.least[w][r];
    const i64 k = want_[w].k, count = l.count;
    if (count <= k) return;
    const u64* key = l.key;
    u32 lo = 0xffffffffu, hi = 0;
    for (i64 p = 0; p < count; ++p) {
      const u32 v = static_cast<u32>(key[p] >> 32);
      lo = std::min(lo, v);
      hi = std::max(hi, v);
    }
    i64 before = 0;  // entries below lo
    while (lo < hi) {
      constexpr int kBits = 7;
      const int shift = std::max(0, 32 - kBits - __builtin_clz(hi - lo));
      std::array<u16, 1 << kBits> tally{};
      const u32 span = hi - lo;
      std::array<u16, 2> dump{};
      for (i64 p = 0; p < count; ++p) {
        const u32 v = static_cast<u32>(key[p] >> 32) - lo;  // wraps below lo
        u16* at = v <= span ? &tally[v >> shift] : &dump[0];
        ++*at;
      }
      std::size_t c = 0;
      while (before + tally[c] < k) before += tally[c++];
      const u32 first = lo + (static_cast<u32>(c) << shift);
      hi = std::min(hi, first + ((u32{1} << shift) - 1));
      lo = first;
      if (before + tally[c] <= k + k / 32) break;  // close enough
    }
    bar = std::max(bar, detail::key_score(static_cast<u64>(hi) << 32));
    const u64 worst = detail::make_key(detail::round_down(static_cast<double>(bar) - 2.0 * l.wide), 0xffffffffu);
    i64 kept = 0;
    for (i64 p = 0; p < count; ++p) {
      const u64 v = l.key[p];
      l.key[kept] = v;
      kept += v <= worst;
    }
    l.count = l.trimmed = kept;
  }

  // Measure the survivors in binary64; keep and report the k best.
  i64 settle(int w, i64 r, Scratch& s) const {
    List& l = s.list[w][static_cast<std::size_t>(r)];
    if (s.q.finite) trim(w, r, s);
    s.exact.resize(static_cast<std::size_t>(l.count));
    measure(
        w, s.q, r, l.count, [&](i64 p) { return static_cast<u32>(l.key[p]); },
        [&](i64 p, double v) { s.exact[static_cast<std::size_t>(p)] = {v, static_cast<u32>(l.key[p])}; });
    const i64 k = std::min(want_[w].k, l.count);
    if (l.count > k) std::nth_element(s.exact.begin(), s.exact.begin() + k, s.exact.end());
    std::sort(s.exact.begin(), s.exact.begin() + k);
    for (i64 c = 0; c < k; ++c) {
      s.id[static_cast<std::size_t>(c)] = s.exact[static_cast<std::size_t>(c)].second;
      s.dist[static_cast<std::size_t>(c)] = s.exact[static_cast<std::size_t>(c)].first;
    }
    if (l.count > k) {
      // The list continues with the exact winners, scored from their distances.
      const double own = s.q.own[w][r];
      const double fuzz = 2.0 * kEps * static_cast<double>(ref_.d + 4) * (own + s.dist[static_cast<std::size_t>(k - 1)]);
      l.wide = std::max(l.wide, detail::round_up(fuzz));  // no kept key is further below its score
      for (i64 c = 0; c < k; ++c) {
        const double score = 0.5 * (own - s.dist[static_cast<std::size_t>(c)]) - fuzz;
        l.key[c] = detail::make_key(detail::round_down(score), s.id[static_cast<std::size_t>(c)]);
      }
      l.count = k;
      if (s.q.finite) s.q.least[w][r] = std::max(s.q.least[w][r], detail::key_score(l.key[k - 1]));
    }
    return k;
  }

  // Beyond the range of the filter every reference is a survivor.
  void every(Scratch& s) const {
    const i64 end = std::min(ref_.n, (first_ + count_) * kRefs);
    for (int w = 0; w < wants_; ++w) {
      for (i64 r = 0; r < s.q.hi - s.q.lo; ++r) {
        List& l = s.list[w][static_cast<std::size_t>(r)];
        for (i64 p = first_ * kRefs; p < end; ++p) {
          const u32 j = reference(p);
          if (same_ && s.q.index[r] == j) continue;
          if (l.count == cap_[w]) settle(w, r, s);
          l.key[l.count++] = j;
        }
      }
    }
  }

  i64 cap_[2] = {0, 0};
  i64 hold_[2] = {0, 0};
  Buffer<u64> held_[2];
  Buffer<Held> state_[2];
};

// All reference rows within a squared radius of each query row, in ascending order.
class Within : public Filter {
 public:
  // Self-query: excludes self (id == row). The ranking supplies the spreads; its length is not used.
  Within(const Source& points, const Ranking& want, const double* radius2, int threads)
      : Filter(points, points, &want, 1, threads), radius2_(radius2), exclude_(nullptr), self_exclude_(true) {}

  // General query: excludes exclude[row] if non-null (0xffffffffu excludes none).
  Within(const Source& ref, const Source& query, const Ranking& want, const double* radius2, const u32* exclude, int threads)
      : Filter(ref, query, &want, 1, threads), radius2_(radius2), exclude_(exclude), self_exclude_(false) {}

  // sink(row, ids, squared distances); one call per query row.
  template <class Sink>
  void run(Sink&& sink) {
    std::vector<std::vector<u32>> found(static_cast<std::size_t>(query_.n));
    struct Scratch {
      detail::Queries q;
      std::vector<double> dist;
    };
    std::vector<Scratch> scratch(static_cast<std::size_t>(threads_));
    for (i64 t = 0; t < tiles_; ++t) {
      pack_references(t);
      const i64 end = std::min(ref_.n, (first_ + count_) * kRefs);
      Pool::instance().run(blocks_, threads_, [&](i64 b, int slot) {
        Scratch& s = scratch[static_cast<std::size_t>(slot)];
        load_queries(b, s.q);
        const i64 rows = s.q.hi - s.q.lo;
        bool ok = s.q.finite;
        for (i64 r = 0; r < rows; ++r) {
          const double own = s.q.own[0][r], reach = radius2_[s.q.index[r]];
          const double fuzz = 2.0 * kEps * static_cast<double>(ref_.d + 4) * (own + reach);
          const float bar = detail::round_down(0.5 * (own - reach) - fuzz);
          s.q.least[0][r] = bar;
          ok = ok && reach < 1e30 && std::isfinite(bar);
        }
        if (!ok) {
          for (i64 r = 0; r < rows; ++r) {
            const u32 qi = s.q.index[r];
            const u32 ex = self_exclude_ ? qi : (exclude_ ? exclude_[qi] : 0xffffffffu);
            auto& list = found[qi];
            for (i64 p = first_ * kRefs; p < end; ++p) {
              const u32 id = reference(p);
              if (id != ex) list.push_back(id);
            }
          }
        } else {
          scan(s.q, 0, [&](int, i64 r, const float*, u32 mask, i64 base, float) {
            const u32 qi = s.q.index[r];
            const u32 ex = self_exclude_ ? qi : (exclude_ ? exclude_[qi] : 0xffffffffu);
            auto& list = found[qi];
            while (mask) {
              const u32 id = reference(base + __builtin_ctz(mask));
              mask &= mask - 1;
              if (id != ex) list.push_back(id);
            }
          }, [] {});
        }
        if (t + 1 < tiles_) return;
        for (i64 r = 0; r < rows; ++r) {
          auto& list = found[s.q.index[r]];
          std::sort(list.begin(), list.end());
          s.dist.resize(list.size());
          measure(
              0, s.q, r, static_cast<i64>(list.size()), [&](i64 p) { return list[static_cast<std::size_t>(p)]; },
              [&](i64 p, double v) { s.dist[static_cast<std::size_t>(p)] = v; });
          sink(static_cast<i64>(s.q.index[r]), list, s.dist);
          std::vector<u32>().swap(list);
        }
      });
    }
  }

 private:
  const double* radius2_;
  const u32* exclude_;
  bool self_exclude_;
};

}  // namespace fissure
