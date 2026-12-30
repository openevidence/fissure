#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#endif

#include "pages.hpp"
#include "rows.hpp"

namespace fissure {

struct ProjMark {
  double t;
  u8 mark;
};

struct HullPt {
  double x;
  double k;
  i64 b;
};

// Open an automatically unlinked temporary file inside $TMPDIR (never hardcoding /tmp
// when $TMPDIR is set). Uses Linux O_TMPFILE when supported, falling back to mkstemp()
// + immediate unlink() in the exact same directory.
inline FILE* open_temp_file() {
#if defined(__unix__) || defined(__APPLE__)
  const char* env = std::getenv("TMPDIR");
  std::string dir = (env && env[0] != '\0') ? std::string(env) : std::string("/tmp");
  while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
  int fd = -1;
#if defined(__linux__) && defined(O_TMPFILE)
  fd = ::open(dir.c_str(), O_RDWR | O_TMPFILE | O_CLOEXEC, 0600);
#endif
  if (fd < 0) {
    std::string tmpl = dir + "/fissure_sort_XXXXXX";
    std::vector<char> path(tmpl.begin(), tmpl.end());
    path.push_back('\0');
#if defined(__linux__)
    fd = ::mkostemp(path.data(), O_CLOEXEC);
#else
    fd = ::mkstemp(path.data());
#endif
    if (fd >= 0) {
      ::unlink(path.data());
    }
  }
  if (fd < 0) {
    throw std::runtime_error("Could not create temporary sort buffer in TMPDIR.");
  }
  FILE* fp = ::fdopen(fd, "w+b");
  if (!fp) {
    ::close(fd);
    throw std::runtime_error("Could not wrap temporary sort file descriptor.");
  }
  return fp;
#else
  FILE* fp = std::tmpfile();
  if (!fp) throw std::runtime_error("Could not create temporary sort buffer.");
  return fp;
#endif
}

inline int seek64(FILE* fp, i64 byte_offset) {
#if defined(__unix__) || defined(__APPLE__)
  return ::fseeko(fp, static_cast<off_t>(byte_offset), SEEK_SET);
#elif defined(_WIN32)
  return ::_fseeki64(fp, static_cast<long long>(byte_offset), SEEK_SET);
#else
  return std::fseek(fp, static_cast<long>(byte_offset), SEEK_SET);
#endif
}

// Visit Source in <= 256 MiB windows, retiring every mapped page via MADV_DONTNEED
// whenever `store != nullptr` OR `retire_mapped` is true (verified read-only mmap even
// after x.moments() has closed RowStore).
template <class Work>
inline void visit_windows(const Source& s, const RowPages* store, bool retire_mapped, Work&& work) {
  if (store) {
    store->original(s, std::forward<Work>(work));
    return;
  }
  if (retire_mapped && s.data != nullptr && !s.ptr && !s.index && !s.columns && !s.table && s.row_stride > 0) {
    const i64 width = std::min(s.n, std::max<i64>(1, RowPages::kBytes / s.row_stride));
    for (i64 first = 0; first < s.n; first += width) {
      Source part = s;
      part.data = static_cast<const u8*>(s.data) + first * s.row_stride;
      part.n = std::min(width, s.n - first);
      const void* addr = part.data;
      const i64 nbytes = part.n * s.row_stride;
      try {
        work(part, first);
      } catch (...) {
        RowPages::retire(addr, nbytes);
        throw;
      }
      RowPages::retire(addr, nbytes);
    }
    return;
  }
  work(s, 0);
}

// Compute exact knot-free O(M) Grenander (1956) Least Concave Majorant chord
// binomial LLR on the right tail t >= median(t) for an already-sorted array
// `p[0..n)`. If `req_mask != 0`, a chord interval (x_m, x_c] counts only when
// it contains at least one row with `(p[i].mark & req_mask) != 0`.
inline double grenander_lcm_sorted(const ProjMark* p, i64 n, u8 req_mask) {
  if (n < 4) return -std::numeric_limits<double>::infinity();
  const double t0 = (n & 1) ? p[n / 2].t : 0.5 * (p[n / 2 - 1].t + p[n / 2].t);
  const ProjMark* tail = std::lower_bound(p, p + n, t0, [](const ProjMark& a, double v) {
    return a.t < v;
  });
  const i64 m_cnt = static_cast<i64>((p + n) - tail);
  if (m_cnt < 4) return -std::numeric_limits<double>::infinity();

  std::vector<HullPt> hull;
  hull.reserve(64);
  auto push_hull = [&](double xk, double yk, i64 bk) {
    while (hull.size() >= 2) {
      const HullPt& h1 = hull[hull.size() - 2];
      const HullPt& h2 = hull[hull.size() - 1];
      if ((h2.k - h1.k) * (xk - h2.x) <= (yk - h2.k) * (h2.x - h1.x)) {
        hull.pop_back();
      } else {
        break;
      }
    }
    hull.push_back({xk, yk, bk});
  };
  if (t0 < tail[0].t) push_hull(t0, 0.0, 0);
  i64 b_acc = 0;
  for (i64 i = 0; i < m_cnt; ++i) {
    if (req_mask && (tail[i].mark & req_mask)) ++b_acc;
    if (i + 1 == m_cnt || tail[i].t < tail[i + 1].t) {
      push_hull(tail[i].t, static_cast<double>(i + 1), b_acc);
    }
  }
  if (hull.size() < 2) return -std::numeric_limits<double>::infinity();

  const double e_m = std::exp(1.0) * static_cast<double>(m_cnt);
  double best = -std::numeric_limits<double>::infinity();
  std::size_t ci = 0;
  b_acc = 0;
  for (i64 i = 0; i < m_cnt; ++i) {
    if (req_mask && (tail[i].mark & req_mask)) ++b_acc;
    if (i + 1 < m_cnt && !(tail[i].t < tail[i + 1].t)) continue;
    const double xm = tail[i].t;
    const double km = static_cast<double>(i + 1);
    while (ci + 1 < hull.size() && xm >= hull[ci + 1].x) ++ci;
    if (ci + 1 >= hull.size()) break;
    const HullPt& ha = hull[ci];
    const HullPt& hc = hull[ci + 1];
    if (!(xm > ha.x) || !(xm < hc.x)) continue;
    if (req_mask && (hc.b - b_acc <= 0)) continue;
    const double l_tot = hc.x - ha.x;
    const double l2 = hc.x - xm;
    if (!(l_tot > 0.0) || !(l2 > 0.0)) continue;
    const double n1 = std::max(km - ha.k - 1.0, 0.0);
    const double n2 = std::max(hc.k - km - 1.0, 0.0);
    const double nt = n1 + n2;
    if (!(nt >= 1.0)) continue;
    const double p0 = l2 / l_tot;
    if (!(n2 > nt * p0)) continue;
    const double ph = n2 / nt;
    double t_val = n2 * std::log(ph / p0);
    if (n1 > 0.0) {
      t_val += n1 * std::log(std::max(1.0 - ph, 1e-300) / (1.0 - p0));
    }
    const double pen = t_val - 2.0 * std::log(e_m / nt);
    if (pen > best) best = pen;
  }
  return best;
}

inline double grenander_lcm_bump_marked(ProjMark* p, i64 n, u8 req_mask) {
  if (n < 4) return -std::numeric_limits<double>::infinity();
  std::sort(p, p + n, [](const ProjMark& a, const ProjMark& b) {
    return a.t < b.t;
  });
  return grenander_lcm_sorted(p, n, req_mask);
}

inline double grenander_lcm_bump_inplace(double* t, i64 n) {
  std::vector<ProjMark> pm(static_cast<std::size_t>(std::max<i64>(0, n)));
  for (i64 i = 0; i < n; ++i) pm[static_cast<std::size_t>(i)] = {t[i], 1};
  return grenander_lcm_bump_marked(pm.data(), n, 0);
}

// Bounded-RAM external K-way merge Grenander LCM for huge n (> mem_cap rows):
// Streams sorted runs of at most `run_cap` ProjMark entries into an automatically
// unlinked temporary file inside $TMPDIR, then performs exact O(1)-RAM K-way merge passes
// with 64-bit fseeko so peak host heap stays strictly <= ~160 MiB even at 150M+ rows.
class ExternalProjSort {
 public:
  struct Run {
    i64 offset;
    i64 count;
  };

  explicit ExternalProjSort(i64 run_cap) : run_cap_(std::max<i64>(4, run_cap)) {
    buf_.reserve(static_cast<std::size_t>(run_cap_));
    fp_ = open_temp_file();
  }
  ~ExternalProjSort() {
    if (fp_) std::fclose(fp_);
  }
  ExternalProjSort(const ExternalProjSort&) = delete;
  ExternalProjSort& operator=(const ExternalProjSort&) = delete;

  void push(double t, u8 mark) {
    buf_.push_back({t, mark});
    if (static_cast<i64>(buf_.size()) >= run_cap_) flush_run();
  }

  void finish() {
    if (!buf_.empty()) flush_run();
  }

  i64 total() const { return total_; }

  template <class Fn>
  void merge_visit(double sign, Fn&& fn) const {
    if (total_ <= 0) return;
    const std::size_t k_runs = runs_.size();
    const std::size_t chunk_elems = std::max<std::size_t>(64, (std::size_t{1} << 18) / std::max<std::size_t>(1, k_runs));
    struct Cursor {
      i64 pos;
      i64 end;
      std::size_t cur = 0;
      std::size_t len = 0;
      std::vector<ProjMark> page;
    };
    std::vector<Cursor> curs(k_runs);
    auto refill = [&](std::size_t r) -> bool {
      Cursor& c = curs[r];
      if (sign > 0.0) {
        if (c.pos >= c.end) return false;
        const i64 take = std::min<i64>(static_cast<i64>(chunk_elems), c.end - c.pos);
        c.page.resize(static_cast<std::size_t>(take));
        if (seek64(fp_, c.pos * static_cast<i64>(sizeof(ProjMark))) != 0)
          throw std::runtime_error("Temporary sort seek failed.");
        if (std::fread(c.page.data(), sizeof(ProjMark), static_cast<std::size_t>(take), fp_) != static_cast<std::size_t>(take))
          throw std::runtime_error("Temporary sort read failed.");
        c.pos += take;
        c.cur = 0;
        c.len = static_cast<std::size_t>(take);
        return true;
      } else {
        if (c.pos <= c.end) return false;
        const i64 take = std::min<i64>(static_cast<i64>(chunk_elems), c.pos - c.end);
        const i64 start = c.pos - take;
        c.page.resize(static_cast<std::size_t>(take));
        if (seek64(fp_, start * static_cast<i64>(sizeof(ProjMark))) != 0)
          throw std::runtime_error("Temporary sort seek failed.");
        if (std::fread(c.page.data(), sizeof(ProjMark), static_cast<std::size_t>(take), fp_) != static_cast<std::size_t>(take))
          throw std::runtime_error("Temporary sort read failed.");
        std::reverse(c.page.begin(), c.page.end());
        for (auto& e : c.page) e.t = -e.t;
        c.pos = start;
        c.cur = 0;
        c.len = static_cast<std::size_t>(take);
        return true;
      }
    };
    struct HeapItem {
      double t;
      std::size_t run;
      bool operator>(const HeapItem& o) const { return t > o.t; }
    };
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
    for (std::size_t r = 0; r < k_runs; ++r) {
      if (sign > 0.0) {
        curs[r].pos = runs_[r].offset;
        curs[r].end = runs_[r].offset + runs_[r].count;
      } else {
        curs[r].pos = runs_[r].offset + runs_[r].count;
        curs[r].end = runs_[r].offset;
      }
      if (refill(r)) pq.push({curs[r].page[0].t, r});
    }
    while (!pq.empty()) {
      const std::size_t r = pq.top().run;
      pq.pop();
      Cursor& c = curs[r];
      const ProjMark item = c.page[c.cur++];
      fn(item);
      if (c.cur < c.len || refill(r)) {
        pq.push({c.page[c.cur].t, r});
      }
    }
  }

  double grenander_bump(double sign, u8 req_mask) const {
    if (total_ < 4) return -std::numeric_limits<double>::infinity();
    const i64 mid_lo = (total_ - 1) / 2;
    const i64 mid_hi = total_ / 2;
    double v_lo = 0.0, v_hi = 0.0;
    i64 idx = 0;
    merge_visit(sign, [&](const ProjMark& e) {
      if (idx == mid_lo) v_lo = e.t;
      if (idx == mid_hi) v_hi = e.t;
      ++idx;
    });
    const double t0 = (total_ & 1) ? v_hi : 0.5 * (v_lo + v_hi);

    std::vector<HullPt> hull;
    hull.reserve(64);
    auto push_hull = [&](double xk, double yk, i64 bk) {
      while (hull.size() >= 2) {
        const HullPt& h1 = hull[hull.size() - 2];
        const HullPt& h2 = hull[hull.size() - 1];
        if ((h2.k - h1.k) * (xk - h2.x) <= (yk - h2.k) * (h2.x - h1.x)) {
          hull.pop_back();
        } else {
          break;
        }
      }
      hull.push_back({xk, yk, bk});
    };
    i64 m_cnt = 0;
    bool have_cur = false;
    double cur_x = 0.0;
    i64 b_acc = 0;
    merge_visit(sign, [&](const ProjMark& e) {
      if (e.t < t0) return;
      if (!have_cur) {
        if (t0 < e.t) push_hull(t0, 0.0, 0);
        have_cur = true;
        cur_x = e.t;
      } else if (cur_x < e.t) {
        push_hull(cur_x, static_cast<double>(m_cnt), b_acc);
        cur_x = e.t;
      }
      ++m_cnt;
      if (req_mask && (e.mark & req_mask)) ++b_acc;
    });
    if (have_cur) push_hull(cur_x, static_cast<double>(m_cnt), b_acc);
    if (m_cnt < 4 || hull.size() < 2) return -std::numeric_limits<double>::infinity();

    const double e_m = std::exp(1.0) * static_cast<double>(m_cnt);
    double best = -std::numeric_limits<double>::infinity();
    std::size_t ci = 0;
    i64 pos = 0;
    b_acc = 0;
    have_cur = false;
    cur_x = 0.0;
    auto eval_pt = [&](double xm, double km, i64 bm) {
      while (ci + 1 < hull.size() && xm >= hull[ci + 1].x) ++ci;
      if (ci + 1 >= hull.size()) return;
      const HullPt& ha = hull[ci];
      const HullPt& hc = hull[ci + 1];
      if (!(xm > ha.x) || !(xm < hc.x)) return;
      if (req_mask && (hc.b - bm <= 0)) return;
      const double l_tot = hc.x - ha.x;
      const double l2 = hc.x - xm;
      if (!(l_tot > 0.0) || !(l2 > 0.0)) return;
      const double n1 = std::max(km - ha.k - 1.0, 0.0);
      const double n2 = std::max(hc.k - km - 1.0, 0.0);
      const double nt = n1 + n2;
      if (!(nt >= 1.0)) return;
      const double p0 = l2 / l_tot;
      if (!(n2 > nt * p0)) return;
      const double ph = n2 / nt;
      double t_val = n2 * std::log(ph / p0);
      if (n1 > 0.0) {
        t_val += n1 * std::log(std::max(1.0 - ph, 1e-300) / (1.0 - p0));
      }
      const double pen = t_val - 2.0 * std::log(e_m / nt);
      if (pen > best) best = pen;
    };
    merge_visit(sign, [&](const ProjMark& e) {
      if (e.t < t0) return;
      if (!have_cur) {
        have_cur = true;
        cur_x = e.t;
      } else if (cur_x < e.t) {
        eval_pt(cur_x, static_cast<double>(pos), b_acc);
        cur_x = e.t;
      }
      ++pos;
      if (req_mask && (e.mark & req_mask)) ++b_acc;
    });
    if (have_cur) eval_pt(cur_x, static_cast<double>(pos), b_acc);
    return best;
  }

 private:
  void flush_run() {
    std::sort(buf_.begin(), buf_.end(), [](const ProjMark& a, const ProjMark& b) {
      return a.t < b.t;
    });
    if (seek64(fp_, total_ * static_cast<i64>(sizeof(ProjMark))) != 0)
      throw std::runtime_error("Temporary sort seek failed.");
    if (std::fwrite(buf_.data(), sizeof(ProjMark), buf_.size(), fp_) != buf_.size())
      throw std::runtime_error("Temporary sort write failed.");
    runs_.push_back({total_, static_cast<i64>(buf_.size())});
    total_ += static_cast<i64>(buf_.size());
    buf_.clear();
  }

  FILE* fp_ = nullptr;
  i64 run_cap_ = 0;
  i64 total_ = 0;
  std::vector<ProjMark> buf_;
  std::vector<Run> runs_;
};

// Bounded-RAM, paged-mmap-retiring ball-restricted + ray Grenander LCM unimodality sweep.
// Zero O(n_chunks * nb * d) allocation, zero O(N) auxiliary buffers (sub-tiled to <= 65,536 rows),
// direct u16/u32 owner indexing (zero 4*N copy), and <= ~160 MiB peak heap via $TMPDIR-respecting
// ExternalProjSort even on 150M+ connected rows.
inline void unimodal_pairs(
    const Source& s,
    const RowPages* store,
    bool retire_mapped,
    const void* owner,
    i64 owner_bytes,
    const i32* blk_of_site,
    i32 n_blocks,
    const i32* pair_a,
    const i32* pair_b,
    i64 n_pairs,
    double* out_margin,
    int threads,
    i64 mem_cap = 8000000) {
  for (i64 p = 0; p < n_pairs; ++p) out_margin[p] = -1.0;
  if (n_pairs <= 0 || n_blocks < 2 || s.n < 4 || s.d <= 0) return;
  if (owner_bytes != 2 && owner_bytes != 4) {
    throw std::invalid_argument("owner_bytes must be 2 (uint16) or 4 (uint32).");
  }
  const auto* owner16 = (owner_bytes == 2) ? static_cast<const u16*>(owner) : nullptr;
  const auto* owner32 = (owner_bytes == 4) ? static_cast<const u32*>(owner) : nullptr;
  auto owner_at = [&](i64 idx) -> u32 {
    return owner16 ? static_cast<u32>(owner16[idx]) : owner32[idx];
  };

  const i64 n = s.n;
  const i64 d = s.d;
  const std::size_t sd = static_cast<std::size_t>(d);
  const std::size_t nb = static_cast<std::size_t>(n_blocks);
  const i64 chunk = std::max<i64>(1, (i64{1} << 16) / d);
  constexpr i64 kExtTile = i64{1} << 16;  // <= 65,536 rows per streaming tile (dots <= 512 KiB, ch_pm <= 1 MiB)

  // Pass 1: exact deterministic means mu[b] and mu_all with O(nb * d) RAM (ZERO ch_sum wide-table blowup!).
  std::vector<i64> cnt(nb, 0);
  std::vector<double> mu(nb * sd, 0.0);
  std::vector<double> mu_all(sd, 0.0);
  const bool narrow_bands = (nb * sd <= std::size_t{1} << 18);

  visit_windows(s, store, retire_mapped, [&](const Source& win, i64 first) {
    const i64 wn = win.n;
    if (narrow_bands) {
      constexpr i64 kMaxBands = 16;
      const i64 n_bands = std::min<i64>(kMaxBands, std::max<i64>(1, (wn + chunk - 1) / chunk));
      const i64 band_w = (wn + n_bands - 1) / n_bands;
      std::vector<i64> b_cnt(static_cast<std::size_t>(n_bands) * nb, 0);
      std::vector<double> b_sum(static_cast<std::size_t>(n_bands) * nb * sd, 0.0);
      std::vector<double> b_all(static_cast<std::size_t>(n_bands) * sd, 0.0);
      Pool::instance().run(n_bands, threads, [&](i64 bi, int) {
        const i64 a = bi * band_w;
        const i64 e = std::min(wn, a + band_w);
        std::vector<double> row(sd);
        i64* cc = b_cnt.data() + static_cast<std::size_t>(bi) * nb;
        double* sc = b_sum.data() + static_cast<std::size_t>(bi) * nb * sd;
        double* ac = b_all.data() + static_cast<std::size_t>(bi) * sd;
        for (i64 i = a; i < e; ++i) {
          load_normalized(win, i, row.data());
          const i32 b = blk_of_site[owner_at(first + i)];
          for (i64 h = 0; h < d; ++h) ac[static_cast<std::size_t>(h)] += row[static_cast<std::size_t>(h)];
          if (b >= 0 && b < n_blocks) {
            cc[static_cast<std::size_t>(b)] += 1;
            double* sb = sc + static_cast<std::size_t>(b) * sd;
            for (i64 h = 0; h < d; ++h) sb[static_cast<std::size_t>(h)] += row[static_cast<std::size_t>(h)];
          }
        }
      });
      for (i64 bi = 0; bi < n_bands; ++bi) {
        const i64* cc = b_cnt.data() + static_cast<std::size_t>(bi) * nb;
        const double* sc = b_sum.data() + static_cast<std::size_t>(bi) * nb * sd;
        const double* ac = b_all.data() + static_cast<std::size_t>(bi) * sd;
        for (i64 h = 0; h < d; ++h) mu_all[static_cast<std::size_t>(h)] += ac[static_cast<std::size_t>(h)];
        for (std::size_t b = 0; b < nb; ++b) {
          cnt[b] += cc[b];
          double* mb = mu.data() + b * sd;
          const double* sb = sc + b * sd;
          for (i64 h = 0; h < d; ++h) mb[static_cast<std::size_t>(h)] += sb[static_cast<std::size_t>(h)];
        }
      }
    } else {
      const i64 slab = std::max<i64>(1, std::min<i64>(wn, (i64{1} << 20) / d));
      std::vector<double> buf(static_cast<std::size_t>(slab) * sd);
      std::vector<i32> blks(static_cast<std::size_t>(slab));
      const i64 col_blk = std::max<i64>(64, (d + threads - 1) / std::max(1, threads));
      for (i64 a = 0; a < wn; a += slab) {
        const i64 e = std::min(wn, a + slab);
        const i64 m_rows = e - a;
        parallel_for(m_rows, std::max<i64>(1, m_rows / std::max(1, threads)), threads, [&](i64 r0, i64 r1, int) {
          for (i64 r = r0; r < r1; ++r) {
            load_normalized(win, a + r, buf.data() + static_cast<std::size_t>(r) * sd);
            blks[static_cast<std::size_t>(r)] = blk_of_site[owner_at(first + a + r)];
          }
        });
        for (i64 r = 0; r < m_rows; ++r) {
          const i32 b = blks[static_cast<std::size_t>(r)];
          if (b >= 0 && b < n_blocks) cnt[static_cast<std::size_t>(b)] += 1;
        }
        parallel_for(d, col_blk, threads, [&](i64 h0, i64 h1, int) {
          for (i64 r = 0; r < m_rows; ++r) {
            const double* xr = buf.data() + static_cast<std::size_t>(r) * sd;
            for (i64 h = h0; h < h1; ++h) mu_all[static_cast<std::size_t>(h)] += xr[static_cast<std::size_t>(h)];
            const i32 b = blks[static_cast<std::size_t>(r)];
            if (b >= 0 && b < n_blocks) {
              double* mb = mu.data() + static_cast<std::size_t>(b) * sd;
              for (i64 h = h0; h < h1; ++h) mb[static_cast<std::size_t>(h)] += xr[static_cast<std::size_t>(h)];
            }
          }
        });
      }
    }
  });

  const double inv_n = 1.0 / static_cast<double>(n);
  for (i64 h = 0; h < d; ++h) mu_all[static_cast<std::size_t>(h)] *= inv_n;
  for (std::size_t b = 0; b < nb; ++b) {
    if (cnt[b] > 0) {
      const double inv_b = 1.0 / static_cast<double>(cnt[b]);
      double* mb = mu.data() + b * sd;
      for (i64 h = 0; h < d; ++h) mb[static_cast<std::size_t>(h)] *= inv_b;
    }
  }

  std::vector<u8> needed(nb, 0);
  for (i64 p = 0; p < n_pairs; ++p) {
    if (pair_a[p] >= 0 && pair_a[p] < n_blocks) needed[static_cast<std::size_t>(pair_a[p])] = 1;
    if (pair_b[p] >= 0 && pair_b[p] < n_blocks) needed[static_cast<std::size_t>(pair_b[p])] = 1;
  }
  std::vector<i32> ray_blocks;
  for (i32 b = 0; b < n_blocks; ++b) {
    if (needed[static_cast<std::size_t>(b)] && cnt[static_cast<std::size_t>(b)] > 0) ray_blocks.push_back(b);
  }

  // Pass 2: ray bump and exact shift-invariant within-block RMS^2 per needed block
  // (in-memory for n <= mem_cap, bounded <= 65,536-row sub-tiled ExternalProjSort otherwise).
  std::vector<double> ray_bump(nb, 1.0);
  std::vector<double> ray_d2(nb, 0.0);
  std::vector<double> rms2(nb, 0.0);
  std::vector<ProjMark> pm_buf;
  if (n <= mem_cap) pm_buf.resize(static_cast<std::size_t>(n));
  std::vector<double> u_vec(sd);
  constexpr i64 kRmsBand = 1024;

  for (i32 b : ray_blocks) {
    const double* mb = mu.data() + static_cast<std::size_t>(b) * sd;
    double n2 = 0.0;
    for (i64 h = 0; h < d; ++h) {
      const double v = mb[static_cast<std::size_t>(h)] - mu_all[static_cast<std::size_t>(h)];
      u_vec[static_cast<std::size_t>(h)] = v;
      n2 += v * v;
    }
    const double nrm = std::sqrt(n2);
    if (!(nrm > 1e-12)) {
      ray_d2[static_cast<std::size_t>(b)] = 0.0;
      ray_bump[static_cast<std::size_t>(b)] = -1.0;
      continue;
    }
    ray_d2[static_cast<std::size_t>(b)] = n2;
    const double inv_nrm = 1.0 / nrm;
    for (i64 h = 0; h < d; ++h) u_vec[static_cast<std::size_t>(h)] *= inv_nrm;

    double sum_dev2 = 0.0;
    if (n <= mem_cap) {
      visit_windows(s, store, retire_mapped, [&](const Source& win, i64 first) {
        const i64 n_bands = (win.n + kRmsBand - 1) / kRmsBand;
        std::vector<double> band_d2(static_cast<std::size_t>(n_bands), 0.0);
        parallel_for(n_bands, 1, threads, [&](i64 b0, i64 b1, int) {
          std::vector<double> row(sd);
          for (i64 bi_band = b0; bi_band < b1; ++bi_band) {
            const i64 r0 = bi_band * kRmsBand;
            const i64 r1 = std::min(win.n, r0 + kRmsBand);
            double acc = 0.0;
            for (i64 i = r0; i < r1; ++i) {
              load_normalized(win, i, row.data());
              const bool is_b = (blk_of_site[owner_at(first + i)] == b);
              double dot = 0.0;
              if (is_b) {
                for (i64 h = 0; h < d; ++h) {
                  const double rv = row[static_cast<std::size_t>(h)];
                  dot += rv * u_vec[static_cast<std::size_t>(h)];
                  const double diff = rv - mb[static_cast<std::size_t>(h)];
                  acc += diff * diff;
                }
              } else {
                for (i64 h = 0; h < d; ++h) dot += row[static_cast<std::size_t>(h)] * u_vec[static_cast<std::size_t>(h)];
              }
              pm_buf[static_cast<std::size_t>(first + i)] = {dot, static_cast<u8>(is_b ? 1 : 0)};
            }
            band_d2[static_cast<std::size_t>(bi_band)] = acc;
          }
        });
        for (i64 bi_band = 0; bi_band < n_bands; ++bi_band) sum_dev2 += band_d2[static_cast<std::size_t>(bi_band)];
      });
      rms2[static_cast<std::size_t>(b)] = sum_dev2 / static_cast<double>(cnt[static_cast<std::size_t>(b)]);
      ray_bump[static_cast<std::size_t>(b)] = grenander_lcm_bump_marked(pm_buf.data(), n, 1);
    } else {
      ExternalProjSort ext(mem_cap);
      std::vector<double> tile_dots(static_cast<std::size_t>(kExtTile));
      std::vector<double> tile_dev2(static_cast<std::size_t>(kExtTile));
      visit_windows(s, store, retire_mapped, [&](const Source& win, i64 first) {
        for (i64 t0 = 0; t0 < win.n; t0 += kExtTile) {
          const i64 tn = std::min(kExtTile, win.n - t0);
          parallel_for(tn, chunk, threads, [&](i64 a, i64 e, int) {
            std::vector<double> row(sd);
            for (i64 r = a; r < e; ++r) {
              load_normalized(win, t0 + r, row.data());
              const bool is_b = (blk_of_site[owner_at(first + t0 + r)] == b);
              double dot = 0.0;
              double d2v = 0.0;
              if (is_b) {
                for (i64 h = 0; h < d; ++h) {
                  const double rv = row[static_cast<std::size_t>(h)];
                  dot += rv * u_vec[static_cast<std::size_t>(h)];
                  const double diff = rv - mb[static_cast<std::size_t>(h)];
                  d2v += diff * diff;
                }
              } else {
                for (i64 h = 0; h < d; ++h) dot += row[static_cast<std::size_t>(h)] * u_vec[static_cast<std::size_t>(h)];
              }
              tile_dots[static_cast<std::size_t>(r)] = dot;
              tile_dev2[static_cast<std::size_t>(r)] = d2v;
            }
          });
          for (i64 r = 0; r < tn; ++r) {
            const bool is_b = (blk_of_site[owner_at(first + t0 + r)] == b);
            if (is_b) sum_dev2 += tile_dev2[static_cast<std::size_t>(r)];
            ext.push(tile_dots[static_cast<std::size_t>(r)], static_cast<u8>(is_b ? 1 : 0));
          }
        }
      });
      rms2[static_cast<std::size_t>(b)] = sum_dev2 / static_cast<double>(cnt[static_cast<std::size_t>(b)]);
      ext.finish();
      ray_bump[static_cast<std::size_t>(b)] = ext.grenander_bump(1.0, 1);
    }
  }

  // Count incident unimodal spokes per block in the stalled forest.
  std::vector<i64> deg_uni(nb, 0);
  for (i64 p = 0; p < n_pairs; ++p) {
    const i32 bi = pair_a[p];
    const i32 bj = pair_b[p];
    if (bi < 0 || bi >= n_blocks || bj < 0 || bj >= n_blocks) continue;
    if (cnt[static_cast<std::size_t>(bi)] <= 0 || cnt[static_cast<std::size_t>(bj)] <= 0) continue;
    if (ray_bump[static_cast<std::size_t>(bj)] <= 0.0) deg_uni[static_cast<std::size_t>(bi)] += 1;
    if (ray_bump[static_cast<std::size_t>(bi)] <= 0.0) deg_uni[static_cast<std::size_t>(bj)] += 1;
  }

  // Pass 3: exact D-dimensional ball-restricted pairwise Grenander LCM bump (O(1) RAM early skip on m_other!).
  std::vector<double> mid(sd);
  for (i64 p = 0; p < n_pairs; ++p) {
    const i32 bi = pair_a[p];
    const i32 bj = pair_b[p];
    if (bi < 0 || bi >= n_blocks || bj < 0 || bj >= n_blocks) continue;
    if (cnt[static_cast<std::size_t>(bi)] <= 0 || cnt[static_cast<std::size_t>(bj)] <= 0) continue;
    bool i_core = (cnt[static_cast<std::size_t>(bi)] > cnt[static_cast<std::size_t>(bj)]) &&
                  (ray_d2[static_cast<std::size_t>(bi)] <= rms2[static_cast<std::size_t>(bi)]);
    bool j_core = (cnt[static_cast<std::size_t>(bj)] > cnt[static_cast<std::size_t>(bi)]) &&
                  (ray_d2[static_cast<std::size_t>(bj)] <= rms2[static_cast<std::size_t>(bj)]);
    if (!i_core && ray_bump[static_cast<std::size_t>(bi)] > 0.0) continue;
    if (!j_core && ray_bump[static_cast<std::size_t>(bj)] > 0.0) continue;

    const double* mi = mu.data() + static_cast<std::size_t>(bi) * sd;
    const double* mj = mu.data() + static_cast<std::size_t>(bj) * sd;
    double n2 = 0.0;
    for (i64 h = 0; h < d; ++h) {
      const double dh = mi[static_cast<std::size_t>(h)] - mj[static_cast<std::size_t>(h)];
      u_vec[static_cast<std::size_t>(h)] = dh;
      mid[static_cast<std::size_t>(h)] = 0.5 * (mi[static_cast<std::size_t>(h)] + mj[static_cast<std::size_t>(h)]);
      n2 += dh * dh;
    }
    const double nrm = std::sqrt(n2);
    if (!(nrm > 1e-12)) continue;
    const double inv_nrm = 1.0 / nrm;
    for (i64 h = 0; h < d; ++h) u_vec[static_cast<std::size_t>(h)] *= inv_nrm;

    // Pass 3a: O(1)-RAM exact r2_ij = mean_{bi U bj} ||x - mid||^2 (deterministic chunk reduction).
    double r2_sum = 0.0;
    i64 nij = 0;
    visit_windows(s, store, retire_mapped, [&](const Source& win, i64 first) {
      const i64 n_ch = (win.n + chunk - 1) / chunk;
      std::vector<double> ch_r2(static_cast<std::size_t>(n_ch), 0.0);
      std::vector<i64> ch_c(static_cast<std::size_t>(n_ch), 0);
      Pool::instance().run(n_ch, threads, [&](i64 c, int) {
        const i64 a = c * chunk;
        const i64 e = std::min(win.n, a + chunk);
        std::vector<double> row(sd);
        double rs = 0.0;
        i64 cs = 0;
        for (i64 i = a; i < e; ++i) {
          const i32 b = blk_of_site[owner_at(first + i)];
          if (b != bi && b != bj) continue;
          load_normalized(win, i, row.data());
          double d2 = 0.0;
          for (i64 h = 0; h < d; ++h) {
            const double df = row[static_cast<std::size_t>(h)] - mid[static_cast<std::size_t>(h)];
            d2 += df * df;
          }
          rs += d2;
          ++cs;
        }
        ch_r2[static_cast<std::size_t>(c)] = rs;
        ch_c[static_cast<std::size_t>(c)] = cs;
      });
      for (i64 c = 0; c < n_ch; ++c) {
        r2_sum += ch_r2[static_cast<std::size_t>(c)];
        nij += ch_c[static_cast<std::size_t>(c)];
      }
    });
    if (nij <= 0) continue;
    const double r2_ij = r2_sum / static_cast<double>(nij);
    // Zero-constant 1D radial spoke-tail law along u_out = (mu_spoke - mu_hub) / ||...||:
    // U1d's directional hub-spoke bypass applies only when the spoke is a genuine outward-decaying
    // heavy-tail ray (positive 3rd central moment AND larger 1D radial variance than the hub),
    // never when the spoke is a symmetric/rounded biological branch sharing a differentiation axis.
    bool leptokurtic_majority_hub = false;
    if (i_core || j_core) {
      const i32 b_hub = i_core ? bi : bj;
      const i32 b_spk = i_core ? bj : bi;
      const double* m_h = mu.data() + static_cast<std::size_t>(b_hub) * sd;
      const double* m_s = mu.data() + static_cast<std::size_t>(b_spk) * sd;
      const double sgn = i_core ? -1.0 : 1.0;
      double sh2 = 0.0, sh3 = 0.0, sh4 = 0.0, ss2 = 0.0, ss3 = 0.0, ss4 = 0.0;
      i64 nh = 0, ns = 0;
      visit_windows(s, store, retire_mapped, [&](const Source& win, i64 first) {
        const i64 n_ch = (win.n + chunk - 1) / chunk;
        std::vector<double> ch_h2(static_cast<std::size_t>(n_ch), 0.0);
        std::vector<double> ch_h3(static_cast<std::size_t>(n_ch), 0.0);
        std::vector<double> ch_h4(static_cast<std::size_t>(n_ch), 0.0);
        std::vector<double> ch_s2(static_cast<std::size_t>(n_ch), 0.0);
        std::vector<double> ch_s3(static_cast<std::size_t>(n_ch), 0.0);
        std::vector<double> ch_s4(static_cast<std::size_t>(n_ch), 0.0);
        std::vector<i64> ch_nh(static_cast<std::size_t>(n_ch), 0);
        std::vector<i64> ch_ns(static_cast<std::size_t>(n_ch), 0);
        Pool::instance().run(n_ch, threads, [&](i64 c, int) {
          const i64 a = c * chunk, e = std::min(win.n, a + chunk);
          std::vector<double> row(sd);
          double lh2 = 0.0, lh3 = 0.0, lh4 = 0.0, ls2 = 0.0, ls3 = 0.0, ls4 = 0.0;
          i64 lnh = 0, lns = 0;
          for (i64 ii = a; ii < e; ++ii) {
            const i32 b = blk_of_site[owner_at(first + ii)];
            if (b != b_hub && b != b_spk) continue;
            load_normalized(win, ii, row.data());
            const double* mc = (b == b_hub) ? m_h : m_s;
            double dt = 0.0;
            for (i64 h = 0; h < d; ++h) {
              dt += (row[static_cast<std::size_t>(h)] - mc[static_cast<std::size_t>(h)]) *
                    (sgn * u_vec[static_cast<std::size_t>(h)]);
            }
            const double dt2 = dt * dt;
            if (b == b_hub) { lh2 += dt2; lh3 += dt2 * dt; lh4 += dt2 * dt2; ++lnh; }
            else { ls2 += dt2; ls3 += dt2 * dt; ls4 += dt2 * dt2; ++lns; }
          }
          ch_h2[static_cast<std::size_t>(c)] = lh2;
          ch_h3[static_cast<std::size_t>(c)] = lh3;
          ch_h4[static_cast<std::size_t>(c)] = lh4;
          ch_s2[static_cast<std::size_t>(c)] = ls2;
          ch_s3[static_cast<std::size_t>(c)] = ls3;
          ch_s4[static_cast<std::size_t>(c)] = ls4;
          ch_nh[static_cast<std::size_t>(c)] = lnh;
          ch_ns[static_cast<std::size_t>(c)] = lns;
        });
        for (i64 c = 0; c < n_ch; ++c) {
          sh2 += ch_h2[static_cast<std::size_t>(c)];
          sh3 += ch_h3[static_cast<std::size_t>(c)];
          sh4 += ch_h4[static_cast<std::size_t>(c)];
          ss2 += ch_s2[static_cast<std::size_t>(c)];
          ss3 += ch_s3[static_cast<std::size_t>(c)];
          ss4 += ch_s4[static_cast<std::size_t>(c)];
          nh += ch_nh[static_cast<std::size_t>(c)];
          ns += ch_ns[static_cast<std::size_t>(c)];
        }
      });
      bool is_tail = false;
      if (nh >= 2 && ns >= 3 && sh2 > 0.0 && ss2 > 0.0) {
        const double va = sh2 / static_cast<double>(nh);
        const double vb = ss2 / static_cast<double>(ns);
        const double kh4 = sh4 / static_cast<double>(nh);
        const i64 n_out_hub = std::max<i64>(0, n - cnt[static_cast<std::size_t>(bi)] - cnt[static_cast<std::size_t>(bj)]);
        const bool multi_spoke = deg_uni[static_cast<std::size_t>(b_hub)] >= 2;
        const bool spoke_skew_ok = (ss3 > 0.0) && (vb > va);
        bool subexp_tail = false;
        // Exact Exp(1) subexponential boundary (gamma1 > 2, beta2 > 9) + Pearson (1916) two-point excess:
        // Appending a genuine subexponential outer tail increases (beta2 - gamma1^2), whereas a compact
        // separate cluster pushes the joint marginal toward a two-point Bernoulli mixture (beta2 - gamma1^2 -> 1).
        if ((nh > n_out_hub) && (ss3 > 0.0) && (vb > va) && (sh3 > 0.0)) {
          const double sh3_r = (sh3 / static_cast<double>(nh)) / std::pow(va, 1.5);
          const double kh4_r = kh4 / (va * va);
          if (sh3_r > 2.0 && kh4_r > 9.0) {
            const double d_mu = nrm;
            const double ntot = static_cast<double>(nh + ns);
            const double j_off = (static_cast<double>(ns) / ntot) * d_mu;
            const double dh = -j_off;
            const double ds = d_mu - j_off;
            // Exact algebraic parallel-axis moments of hub U spoke from already-computed central moments!
            const double j2 = (sh2 + static_cast<double>(nh) * dh * dh) +
                              (ss2 + static_cast<double>(ns) * ds * ds);
            const double j3 = (sh3 + 3.0 * dh * sh2 + static_cast<double>(nh) * dh * dh * dh) +
                              (ss3 + 3.0 * ds * ss2 + static_cast<double>(ns) * ds * ds * ds);
            const double j4 = (sh4 + 4.0 * dh * sh3 + 6.0 * dh * dh * sh2 + static_cast<double>(nh) * dh * dh * dh * dh) +
                              (ss4 + 4.0 * ds * ss3 + 6.0 * ds * ds * ss2 + static_cast<double>(ns) * ds * ds * ds * ds);
            const double jv = j2 / ntot;
            if (jv > 0.0) {
              const double js3_r = (j3 / ntot) / std::pow(jv, 1.5);
              const double jk4_r = (j4 / ntot) / (jv * jv);
              subexp_tail = (jk4_r - js3_r * js3_r) > (kh4_r - sh3_r * sh3_r);
            }
          }
        }
        is_tail = (spoke_skew_ok && multi_spoke) || subexp_tail;
        leptokurtic_majority_hub = subexp_tail;
      }
      if (!is_tail) {
        i_core = false;
        j_core = false;
        if (ray_bump[static_cast<std::size_t>(bi)] > 0.0 || ray_bump[static_cast<std::size_t>(bj)] > 0.0) continue;
      }
    }

    // Pass 3b: count m_other and gather ball projections.
    // In-memory when n <= mem_cap; sub-tiled (<= 65,536 rows/tile) ExternalProjSort otherwise!
    const i64 need_other = leptokurtic_majority_hub ? i64{0} : std::min(cnt[static_cast<std::size_t>(bi)], cnt[static_cast<std::size_t>(bj)]);
    if (n <= mem_cap) {
      i64 m_ball = 0;
      i64 m_other = 0;
      visit_windows(s, store, retire_mapped, [&](const Source& win, i64 first) {
        const i64 n_ch = (win.n + chunk - 1) / chunk;
        std::vector<std::vector<ProjMark>> ch_pm(static_cast<std::size_t>(n_ch));
        std::vector<i64> ch_oth(static_cast<std::size_t>(n_ch), 0);
        Pool::instance().run(n_ch, threads, [&](i64 c, int) {
          const i64 a = c * chunk;
          const i64 e = std::min(win.n, a + chunk);
          std::vector<double> row(sd);
          auto& dst = ch_pm[static_cast<std::size_t>(c)];
          i64 oth = 0;
          for (i64 i = a; i < e; ++i) {
            const i32 b = blk_of_site[owner_at(first + i)];
            load_normalized(win, i, row.data());
            if (b == bi || b == bj) {
              double dot = 0.0;
              for (i64 h = 0; h < d; ++h) dot += row[static_cast<std::size_t>(h)] * u_vec[static_cast<std::size_t>(h)];
              dst.push_back({dot, static_cast<u8>(b == bi ? 1 : 2)});
            } else {
              double d2 = 0.0;
              for (i64 h = 0; h < d; ++h) {
                const double df = row[static_cast<std::size_t>(h)] - mid[static_cast<std::size_t>(h)];
                d2 += df * df;
              }
              if (d2 <= r2_ij) {
                double dot = 0.0;
                for (i64 h = 0; h < d; ++h) dot += row[static_cast<std::size_t>(h)] * u_vec[static_cast<std::size_t>(h)];
                dst.push_back({dot, 0});
                ++oth;
              }
            }
          }
          ch_oth[static_cast<std::size_t>(c)] = oth;
        });
        for (i64 c = 0; c < n_ch; ++c) {
          m_other += ch_oth[static_cast<std::size_t>(c)];
          const auto& src_c = ch_pm[static_cast<std::size_t>(c)];
          for (const auto& e : src_c) pm_buf[static_cast<std::size_t>(m_ball++)] = e;
        }
      });
      if (m_ball < 4 || m_other < need_other) continue;
      double mx = -std::numeric_limits<double>::infinity();
      if (!i_core) {
        const double pen_pos = grenander_lcm_bump_marked(pm_buf.data(), m_ball, 1);
        if (pen_pos > 0.0) continue;
        mx = std::max(mx, pen_pos);
        if (!j_core) {
          std::reverse(pm_buf.begin(), pm_buf.begin() + m_ball);
          for (i64 i = 0; i < m_ball; ++i) pm_buf[static_cast<std::size_t>(i)].t = -pm_buf[static_cast<std::size_t>(i)].t;
          const double pen_neg = grenander_lcm_sorted(pm_buf.data(), m_ball, 2);
          if (pen_neg > 0.0) continue;
          mx = std::max(mx, pen_neg);
        }
      } else {
        for (i64 i = 0; i < m_ball; ++i) pm_buf[static_cast<std::size_t>(i)].t = -pm_buf[static_cast<std::size_t>(i)].t;
        const double pen_neg = grenander_lcm_bump_marked(pm_buf.data(), m_ball, 2);
        if (pen_neg > 0.0) continue;
        mx = std::max(mx, pen_neg);
      }
      if (mx <= 0.0) out_margin[p] = std::isfinite(mx) ? -mx : 0.0;
    } else {
      i64 m_other = 0;
      visit_windows(s, store, retire_mapped, [&](const Source& win, i64 first) {
        const i64 n_ch = (win.n + chunk - 1) / chunk;
        std::vector<i64> ch_oth(static_cast<std::size_t>(n_ch), 0);
        Pool::instance().run(n_ch, threads, [&](i64 c, int) {
          const i64 a = c * chunk;
          const i64 e = std::min(win.n, a + chunk);
          std::vector<double> row(sd);
          i64 oth = 0;
          for (i64 i = a; i < e; ++i) {
            const i32 b = blk_of_site[owner_at(first + i)];
            if (b == bi || b == bj) continue;
            load_normalized(win, i, row.data());
            double d2 = 0.0;
            for (i64 h = 0; h < d; ++h) {
              const double df = row[static_cast<std::size_t>(h)] - mid[static_cast<std::size_t>(h)];
              d2 += df * df;
            }
            if (d2 <= r2_ij) ++oth;
          }
          ch_oth[static_cast<std::size_t>(c)] = oth;
        });
        for (i64 c = 0; c < n_ch; ++c) m_other += ch_oth[static_cast<std::size_t>(c)];
      });
      if (m_other < need_other || nij + m_other < 4) continue;
      ExternalProjSort ext(mem_cap);
      visit_windows(s, store, retire_mapped, [&](const Source& win, i64 first) {
        for (i64 t0 = 0; t0 < win.n; t0 += kExtTile) {
          const i64 tn = std::min(kExtTile, win.n - t0);
          const i64 n_ch = (tn + chunk - 1) / chunk;
          std::vector<std::vector<ProjMark>> ch_pm(static_cast<std::size_t>(n_ch));
          Pool::instance().run(n_ch, threads, [&](i64 c, int) {
            const i64 a = c * chunk;
            const i64 e = std::min(tn, a + chunk);
            std::vector<double> row(sd);
            auto& dst = ch_pm[static_cast<std::size_t>(c)];
            for (i64 r = a; r < e; ++r) {
              const i32 b = blk_of_site[owner_at(first + t0 + r)];
              load_normalized(win, t0 + r, row.data());
              bool take = (b == bi || b == bj);
              if (!take) {
                double d2 = 0.0;
                for (i64 h = 0; h < d; ++h) {
                  const double df = row[static_cast<std::size_t>(h)] - mid[static_cast<std::size_t>(h)];
                  d2 += df * df;
                }
                take = (d2 <= r2_ij);
              }
              if (take) {
                double dot = 0.0;
                for (i64 h = 0; h < d; ++h) dot += row[static_cast<std::size_t>(h)] * u_vec[static_cast<std::size_t>(h)];
                dst.push_back({dot, static_cast<u8>(b == bi ? 1 : (b == bj ? 2 : 0))});
              }
            }
          });
          for (i64 c = 0; c < n_ch; ++c) {
            for (const auto& e : ch_pm[static_cast<std::size_t>(c)]) ext.push(e.t, e.mark);
          }
        }
      });
      ext.finish();
      double mx = -std::numeric_limits<double>::infinity();
      if (!i_core) {
        const double pen_pos = ext.grenander_bump(1.0, 1);
        if (pen_pos > 0.0) continue;
        mx = std::max(mx, pen_pos);
      }
      if (!j_core) {
        const double pen_neg = ext.grenander_bump(-1.0, 2);
        if (pen_neg > 0.0) continue;
        mx = std::max(mx, pen_neg);
      }
      if (mx <= 0.0) out_margin[p] = std::isfinite(mx) ? -mx : 0.0;
    }
  }
}

}  // namespace fissure
