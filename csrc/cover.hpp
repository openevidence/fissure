// Every pilot is retained as a landmark. For a query in pilot ball a,
// a better (or tied) landmark from ball b would give a three-edge path
// a -> query -> landmark -> b of length at most 2 R_a + R_b.
// Test this necessary condition on the small pilot table. No assumption
// about shape, density, ordering, or independence of the balls is needed.
#pragma once
#include "gpu.hpp"
#include <map>

namespace fissure {

// The pilot takes the square root of the site capacity. For a 16-bit
// site ID its chart IDs therefore occupy a single byte. Retain the wider
// representation for a caller that supplies more pilot rows.
class PilotChart {
 public:
  PilotChart() = default;
  PilotChart(i64 atoms, i64 charts) {
    if (charts - 1 <= std::numeric_limits<u8>::max()) small_.reset(atoms);
    else large_.reset(atoms);
  }
  void set(i64 i, u32 value) {
    if (small_.size()) small_[i] = static_cast<u8>(value);
    else large_[i] = static_cast<u16>(value);
  }
  u16 operator[](i64 i) const { return small_.size() ? small_[i] : large_[i]; }

 private:
  Buffer<u8> small_;
  Buffer<u16> large_;
};

class PilotCover {
 public:
  void take(const Source& s, i64 atoms, const float* distance, PilotChart& labels) {
    const i64 h = s.n;
    // In this range all the coordinates use the same raw metric. Else the
    // unpartitioned search also handles subnormal units and rotated tables.
    if (!(s.unit > std::sqrt(kTiny) && s.unit < std::sqrt(std::numeric_limits<double>::max()))) return;
    std::vector<float> radius(static_cast<std::size_t>(h));
    for (i64 a = 0; a < atoms; ++a) radius[labels[a]] = std::max(radius[labels[a]], distance[a]);
    const double operations = static_cast<double>(s.d) + 4.0 + 2.0 * (1.0 + 1.0) + 1.0;
    // At most d fused accumulations, four levels of horizontal sum, two
    // occurrences each of subtraction and scaling, and the square root.
    // Two roundoff units per step also enclose forming gamma. The absolute
    // term allows one normal-boundary error per operation, including those
    // before scaling by at most 1/sqrt(minnormal).
    const double loss = operations * kEps;
    if (!(loss < 1.0)) return;
    const double gamma = loss / (1.0 - loss), absolute = operations * std::sqrt(kTiny);
    if (!(gamma < 1.0)) return;
    auto up = [](double a) { return std::nextafter(a, kInf); };
    std::vector<double> outer(static_cast<std::size_t>(h));
    for (i64 p = 0; p < h; ++p) {
      const double observed = static_cast<double>(std::nextafter(radius[p], std::numeric_limits<float>::infinity()));
      outer[p] = up(up(observed + absolute) / std::nextafter(1.0 - gamma, 0.0));
    }
    // Group pilots which can search the same references. One group with
    // every reference is just the ordinary unsplit search.
    std::map<std::vector<u8>, u16> groups;
    std::vector<u16> propose(static_cast<std::size_t>(h));
    Gauge measure(s, s);
    for (i64 p = 0; p < h; ++p) {
      measure.stand(p);
      std::vector<u8> allowed(static_cast<std::size_t>(h));
      for (i64 q = 0; q < h; ++q) {
        const double limit = up(up(up(2.0 * outer[p] + outer[q]) * up(1.0 + gamma)) + absolute);
        allowed[q] = !(std::sqrt(measure(q)) > limit);
      }
      const auto result = groups.emplace(allowed, static_cast<u16>(groups.size()));
      propose[p] = result.first->second;
      if (result.second) masks_.push_back(std::move(allowed));
    }
    if (groups.size() == 1) {
      masks_.clear();
      return;
    }
    group_ = std::move(propose);
  }

  void prepare(const i64* chosen, i64 capacity, PilotChart& labels) {
    if (masks_.empty()) return;
    chart_ = std::move(labels);
    references_.resize(masks_.size());
    for (std::size_t g = 0; g < masks_.size(); ++g) {
      for (i64 i = 0; i < capacity; ++i)
        if (masks_[g][chart_[chosen[i]]]) references_[g].push_back(static_cast<u32>(i));
    }
  }

  bool ready() const { return !references_.empty(); }

  void assign(const Source& ref, const Source& query, const u32* other, u16* cell, int threads, bool grouped) const {
    const i64 groups = static_cast<i64>(references_.size());
    std::vector<std::vector<u32>> queries(static_cast<std::size_t>(groups));
    for (i64 i = 0; i < query.n; ++i) queries[group_[chart_[other[i]]]].push_back(static_cast<u32>(i));
    if (grouped && ref.dtype == kF32 && query.dtype == kF32 && !ref.columns && !query.columns && !ref.ptr && !query.ptr && !ref.table &&
        !query.table && ref.col_stride == 4 && query.col_stride == 4 && ref.d > 0 && ref.d <= 4096 && ref.unit == query.unit &&
        ref.origin == query.origin && ref.n <= 65536) {
      if (Gpu* gpu = Gpu::get(); gpu && gpu->matrix_ops()) {
        try {
          if (!bank_) bank_ = std::make_unique<integer::CoverBank>(*gpu, ref, references_, threads);
          if (bank_->run(query, references_, queries, other, cell, threads)) return;
        } catch (const std::bad_alloc&) {
          bank_.reset();
        }
      }
    }
    Ranking want;
    want.k = 1;
    want.measured = false;
    std::vector<u32> where, position;
    for (i64 g = 0; g < groups; ++g) {
      const auto& ids = references_[g];
      const auto& block = queries[g];
      if (block.empty()) continue;
      if (ids.empty()) throw std::logic_error("The pilot was not retained.");
      Source local = select(
          ref, static_cast<i64>(ids.size()), [&](i64 i) { return ids[i]; }, where);
      Source part = select(
          query, static_cast<i64>(block.size()), [&](i64 i) { return block[i]; }, position);
      // The filter may be centred on a nearby reference. The final
      // binary64 gauge still uses the original raw values and unit.
      std::vector<double> origin(static_cast<std::size_t>(ref.d)), zero(origin.size());
      load_raw(local, 0, origin.data());
      local.origin = part.origin = origin.data();
      local.mean = part.mean = zero.data();
      nearest(
          local, part, &want, 1, threads,
          [&](int, i64 i, const u32* id, const double*, i64) { cell[other[block[i]]] = static_cast<u16>(ids[id[0]]); }, grouped);
    }
  }

 private:
  mutable std::unique_ptr<integer::CoverBank> bank_;
  PilotChart chart_;
  std::vector<u16> group_;
  std::vector<std::vector<u8>> masks_;
  std::vector<std::vector<u32>> references_;
};
}  // namespace fissure
