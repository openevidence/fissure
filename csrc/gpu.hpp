// Device storage, driver interface and certified nearest-neighbour searches.
// Integer scores or binary32 products exclude distant references. Every
// unresolved distance is ranked by the same binary64 operations as on the
// host, including the choice among ties. The driver is opened on first use;
// the library does not link against a separate runtime.
#pragma once
#include "nearest.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#undef near
#undef far
#elif !defined(__APPLE__)
#include <dlfcn.h>
#include <unistd.h>
#endif
#include <mutex>

namespace fissure {

namespace detail {

inline constexpr char kKernels[] =
#include "gpu_kernels.inc"
    ;
inline constexpr char kMatrix[] =
#include "gpu_matrix.inc"
    ;

// The part of the driver interface that is used.
struct Driver {
  using Address = unsigned long long;
  int (*init)(unsigned) = nullptr;
  int (*device)(int*, int) = nullptr;
  int (*attribute)(int*, int, int) = nullptr;
  int (*retain)(void**, int) = nullptr;
  int (*current)(void*) = nullptr;
  int (*memory)(std::size_t*, std::size_t*) = nullptr;
  int (*load)(void**, const void*, unsigned, int*, void**) = nullptr;
  int (*function)(void**, void*, const char*) = nullptr;
  int (*allocate)(Address*, std::size_t) = nullptr;
  int (*release)(Address) = nullptr;
  int (*pin)(void**, std::size_t, unsigned) = nullptr;
  int (*unpin)(void*) = nullptr;
  int (*stream)(void**, unsigned) = nullptr;
  int (*upload)(Address, const void*, std::size_t, void*) = nullptr;
  int (*download)(void*, Address, std::size_t, void*) = nullptr;
  int (*launch)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**) = nullptr;
  int (*wait)(void*) = nullptr;
  int (*drop_stream)(void*) = nullptr;

  bool open() {
#if defined(__APPLE__)
    return false;
#else
#if defined(_WIN32)
    const HMODULE library = LoadLibraryA("nvcuda.dll");
    const auto find = [&](const char* name) { return reinterpret_cast<void*>(GetProcAddress(library, name)); };
#else
    void* library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    const auto find = [&](const char* name) { return dlsym(library, name); };
#endif
    if (!library) return false;
    bool all = true;
    const auto get = [&](auto& pointer, const char* name) {
      pointer = reinterpret_cast<std::remove_reference_t<decltype(pointer)>>(find(name));
      all = all && pointer;
    };
    get(init, "cuInit");
    get(device, "cuDeviceGet");
    get(attribute, "cuDeviceGetAttribute");
    get(retain, "cuDevicePrimaryCtxRetain");
    get(current, "cuCtxSetCurrent");
    get(memory, "cuMemGetInfo_v2");
    get(load, "cuModuleLoadDataEx");
    get(function, "cuModuleGetFunction");
    get(allocate, "cuMemAlloc_v2");
    get(release, "cuMemFree_v2");
    get(pin, "cuMemHostAlloc");
    get(unpin, "cuMemFreeHost");
    get(stream, "cuStreamCreate");
    get(upload, "cuMemcpyHtoDAsync_v2");
    get(download, "cuMemcpyDtoHAsync_v2");
    get(launch, "cuLaunchKernel");
    get(wait, "cuStreamSynchronize");
    get(drop_stream, "cuStreamDestroy_v2");
    return all;
#endif
  }
};

}  // namespace detail

// The first device of the machine, opened once. Searches take turns on it.
class Gpu : public detail::Driver {
 public:
  enum Kernel {
    kProducts,
    kCandidates,
    kClosest,
    kDecide,
    kPackRows,
    kProjectLine,
    kSelectLine,
    kHeatGather,
    kHeatApply,
    kHeatStep,
    kHeatResidual,
    kHeatCorrect,
    kHeatAdvance,
    kIntPack,
    kIntStripe,
    kIntSettle,
    kDigits,
    kStripeBest,
    kStripeKth,
    kStripeEmit,
    kRefine,
    kInvertRank,
    kNumberLinks,
    kLocateLinks,
    kTransposeLinks,
    kOuterArea,
    kInnerArea,
    kMeetSort,
    kMeetOffset,
    kMeetBack,
    kMeetRow,
    kMeetPairs,
    kMeetDistance,
    kModeScale,
    kModeTimes,
    kModeOff,
    kModeFirst,
    kModeLast,
    kModeTest,
    kModeMix,
    kHeatRepack,
    kHeatProduct,
    kFlux,
    kAcross,
    kBlockPage,
    kPieceMean,
    kBlockMean,
    kPieceMoments,
    kBlockMoments,
    kBlockScatter,
    kPieceForms,
    kKernels
  };

  // Null when there is no usable device, and in a child of the process that opened it.
  static Gpu* get() {
    static Gpu gpu;
#if !defined(_WIN32) && !defined(__APPLE__)
    if (gpu.owner_ != getpid()) return nullptr;
#endif
    return gpu.ready_ ? &gpu : nullptr;
  }

  // A failure other than a lack of memory is an error of this code.
  static void check(int status) {
    if (status == 2) throw std::bad_alloc();
    if (status) throw std::runtime_error("A call to the CUDA driver failed.");
  }

  void run(Kernel k, void* stream, unsigned width, unsigned height, unsigned shared, void** argument) {
    check(launch(kernel_[k], width, height, 1, 256, 1, 1, shared, stream, argument, nullptr));
  }
  void attach() { check(current(context_)); }
  bool matrix_ops() const { return matrix_; }
  i64 block_bytes() const { return shared_; }
  // CUDA's y grid has at most 65,535 blocks. Batch lengths are padded
  // to 256 rows, so round its last supported tile *down* before padding.
  static constexpr i64 grid_rows(i64 height) { return static_cast<i64>(std::numeric_limits<u16>::max()) * height / 256 * 256; }

  std::mutex turn;
  void* streams[2] = {};

 private:
  Gpu() {
#if !defined(_WIN32) && !defined(__APPLE__)
    owner_ = getpid();
#endif
    int device_id = 0;
    void* module = nullptr;
    static const char* const names[kKernels] = {
        "products",        "candidates",   "closest",       "decide",       "pack_rows",    "project_line", "select_line",  "heat_gather",
        "heat_apply",      "heat_step",    "heat_residual", "heat_correct", "heat_advance", "int_pack",     "int_stripe",   "int_settle",
        "digits",          "stripe_best",  "stripe_kth",    "stripe_emit",  "refine",       "invert_rank",  "number_links", "locate_links",
        "transpose_links", "outer_area",   "inner_area",    "meet_sort",    "meet_offset",  "meet_back",    "meet_row",     "meet_pairs",
        "meet_distance",   "mode_scale",   "mode_times",    "mode_off",     "mode_first",   "mode_last",    "mode_test",    "mode_mix",
        "heat_repack",     "heat_product", "flux",          "across",       "block_page",   "piece_mean",   "block_mean",   "piece_moments",
        "block_moments",   "block_scatter", "piece_forms"};
    ready_ = open() && !init(0) && !device(&device_id, 0) && !retain(&context_, device_id) && !current(context_) &&
             !load(&module, detail::kKernels, 0, nullptr, nullptr);
    // Default per-block limit: no opt-in to an enlarged shared region.
    constexpr int kSharedPerBlock = 8;  // CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK
    if (ready_ && attribute(&shared_, kSharedPerBlock, device_id)) shared_ = 0;
    void* fast = nullptr;
    constexpr int kCapabilityMajor = 75;  // CUDA driver attribute
    int major = 0;
    matrix_ = ready_ && !attribute(&major, kCapabilityMajor, device_id) && major >= 8 && !load(&fast, detail::kMatrix, 0, nullptr, nullptr);
    for (int k = 0; k < kKernels && ready_; ++k) {
      if (k >= kIntPack && k <= kRefine) {
        matrix_ = matrix_ && !function(&kernel_[k], fast, names[k]);
      } else {
        ready_ = !function(&kernel_[k], module, names[k]);
      }
    }
    for (void*& s : streams) ready_ = ready_ && !stream(&s, 1);
  }

  void* context_ = nullptr;
  void* kernel_[kKernels] = {};
  int shared_ = 0;
  bool ready_ = false, matrix_ = false;
#if !defined(_WIN32) && !defined(__APPLE__)
  int owner_ = 0;
#endif
};

namespace detail {

// One independent operation owns one queue. Unlike a lock on the whole
// device, a command ordered on this queue cannot stall the host work
// preparing a different component.
class Queue {
 public:
  explicit Queue(Gpu& gpu) : gpu_(gpu) {
    gpu_.attach();
    Gpu::check(gpu_.stream(&stream_, 1));
  }
  Queue(const Queue&) = delete;
  Queue& operator=(const Queue&) = delete;
  ~Queue() { gpu_.drop_stream(stream_); }
  operator void*() const { return stream_; }

 private:
  Gpu& gpu_;
  void* stream_ = nullptr;
};

// Memory on the device, and page-locked memory of the host beside it.
struct Remote {
  Gpu* gpu = nullptr;
  Driver::Address at = 0;
  void* host = nullptr;
  Remote() = default;
  Remote(Gpu& g, std::size_t bytes, bool both) : gpu(&g) {
    if (both) Gpu::check(g.pin(&host, bytes, 0));
    const int status = g.allocate(&at, bytes);
    if (status && host) g.unpin(host), host = nullptr;
    if (status) at = 0;
    Gpu::check(status);
  }
  Remote(Remote&& o) noexcept { swap(o); }
  Remote& operator=(Remote&& o) noexcept {
    swap(o);
    return *this;
  }
  ~Remote() {
    if (host) gpu->unpin(host);
    if (at) gpu->release(at);
  }
  void swap(Remote& o) noexcept {
    std::swap(gpu, o.gpu);
    std::swap(at, o.at);
    std::swap(host, o.host);
  }
  template <class T>
  T* as() const { return static_cast<T*>(host); }
};

}  // namespace detail

// When the device pays. Opening it costs what the processor needs for some 1e11
// products, once: rent until the rent paid would have bought it. A trip to an
// open device costs about 1e10. Tests take them away. And what the device did:
// searches finished and given up, near ties, lists that ran over.
inline double gpu_price = 1e11, gpu_trip = 1e10;
inline std::atomic<double> gpu_rent{0.0};
inline std::atomic<i64> gpu_tally[4];

inline bool gpu_pays(double products) {
  return products >= gpu_trip && gpu_rent.fetch_add(products, std::memory_order_relaxed) + products >= gpu_price;
}

namespace integer {
using Address = detail::Driver::Address;
using Memory = detail::Remote;
struct Points {
  Address raw, code, words, norm, error, origin;
  double inv;
  i32 size, stride, d, tiles;
};

struct Batch {
  Batch(Gpu& gpu, const Source& a, i64 n, bool ref, Memory& origin)
      : raw(gpu, 4 * n * a.d, true), packed(gpu, 32 * ((a.d + 31) / 32) * n, false), norm(gpu, n * 4, false), error(gpu, n * 4, false) {
    if (ref) words = Memory(gpu, 32 * ((a.d + 31) / 32) * n, false);
    x = {raw.at,
         packed.at,
         words.at,
         norm.at,
         error.at,
         origin.at,
         1.0 / a.unit,
         0,
         static_cast<i32>(n),
         static_cast<i32>(a.d),
         static_cast<i32>((a.d + 31) / 32)};
  }
  void send(Gpu& gpu, const Source& a, i64 begin, i64 n, int threads, void* stream, Address monitor) {
    x.size = static_cast<i32>(n);
    const i64 d = a.d;
    auto* page = raw.as<float>();
    parallel_for(n, 256, threads, [&](i64 lo, i64 hi, int) {
      for (i64 i = lo; i < hi; ++i) {
        const i64 index = a.index ? a.index[begin + i] : begin + i;
        std::memcpy(page + i * d, static_cast<const u8*>(a.data) + a.row_stride * index, d * 4);
      }
    });
    Gpu::check(gpu.upload(raw.at, raw.host, n * 4 * d, stream));
    void* arguments[] = {&x, &monitor};
    gpu.run(Gpu::kIntPack, stream, x.stride / 64, 1, 0, arguments);
  }
  Memory raw, packed, words, norm, error;
  Points x;
};

template <class Sink>
bool run(Gpu& gpu, const Source& ref, const Source& query, int threads, Sink&& sink, bool measure) {
  if (ref.ptr || query.ptr || ref.table || query.table || ref.columns || query.columns || ref.col_stride != 4 || query.col_stride != 4 ||
      ref.dtype != kF32 || query.dtype != kF32 || query.d != ref.d || ref.origin != query.origin || ref.unit != query.unit ||
      ref.unit <= std::ldexp(1., -1000) || ref.unit >= std::ldexp(1., 1000) || !ref.n || !query.n || ref.d <= 0 || ref.d > 4096 || ref.n > 65536)
    return false;
  detail::Queue stream(gpu);
  const i64 d = ref.d, refs = (ref.n + 511) / 512 * 512;
  const i64 room = std::min<i64>({Gpu::grid_rows(32), (query.n + 255) / 256 * 256, (i64{1} << 28) / (refs / 64 * 4) / 256 * 256,
                                  std::max<i64>(256, (i64{1} << 25) / (4 * d) / 256 * 256)});
  Memory origin(gpu, 8 * d, true), worst(gpu, 4, true);
  Memory dist;
  if (measure) dist = Memory(gpu, 8 * room, true);
  Memory chosen(gpu, 4 * room, true), partial(gpu, 4 * room * (refs / 64), false);
  Batch r(gpu, ref, refs, true, origin), q(gpu, query, room, false, origin);
  *worst.as<float>() = 0.0f;
  std::memcpy(origin.host, ref.origin, 8 * d);
  Gpu::check(gpu.upload(worst.at, worst.host, 4, stream));
  Gpu::check(gpu.upload(origin.at, origin.host, d * 8, stream));
  r.send(gpu, ref, 0, ref.n, threads, stream, worst.at);
  for (i64 i = 0; i < query.n; i += room) {
    const i64 num = std::min(room, query.n - i);
    q.send(gpu, query, i, num, threads, stream, 0);
    void* a[] = {&q.x, &r.x, &partial.at};
    gpu.run(Gpu::kIntStripe, stream, refs / 512, (num + 31) / 32, 0, a);
    void* b[] = {&q.x, &r.x, &partial.at, &worst.at, &chosen.at, &dist.at};
    gpu.run(Gpu::kIntSettle, stream, (num + 7) / 8, 1, 0, b);
    if (measure) Gpu::check(gpu.download(dist.host, dist.at, 8 * num, stream));
    Gpu::check(gpu.download(chosen.host, chosen.at, 4 * num, stream));
    Gpu::check(gpu.wait(stream));
    for (i64 j = 0; j < num; ++j) {
      const u32* answer = chosen.as<u32>() + j;
      if (*answer >= ref.n) throw std::runtime_error("No candidate reached the integer bound.");
      sink(0, i + j, answer, measure ? dist.as<double>() + j : nullptr, i64{1});
    }
  }
  ++gpu_tally[0];
  return true;
}

// Groups share a small set of immutable reference panels across all file
// windows. A query transfer can cover many panels; only the candidate ids
// need to return to the processor. Distances retain the unmodified unit.
class CoverBank {
  using Lists = std::vector<std::vector<u32>>;
  struct Slice {
    i64 group, start, count, first;
  };
  static constexpr i64 kPage = i64{1} << 25, kSlab = i64{1} << 28;
  static i64 pad(i64 n, i64 width) { return (n + width - 1) / width * width; }
  using Memory = integer::Memory;

 public:
  CoverBank(Gpu& gpu, const Source& ref, const Lists& ids, int threads) : gpu_(gpu), stream_(gpu) {
    const i64 d = ref.d, groups = static_cast<i64>(ids.size()), tiles = (d + 31) / 32;
    i64 sum = 0, most = 0;
    for (const auto& x : ids) {
      if (x.empty()) return;
      most = std::max(most, pad(static_cast<i64>(x.size()), 512));
      sum += pad(static_cast<i64>(x.size()), 512);
    }
    if (!sum || sum * (4 * d + 64 * tiles + 8) > kSlab) return;
    source_ = Memory(gpu, 4 * d * sum, true);
    storage_ = Memory(gpu, sum * (64 * tiles + 8), false);
    centre_ = Memory(gpu, (d + 1) * 8 * groups, true);
    auto* center = centre_.as<double>();
    std::fill_n(center, (d + 1) * groups, 0.0);
    refs_.resize(groups);
    scale_.resize(groups);
    i64 at = 0;
    for (i64 g = 0; g < groups; ++g) {
      const i64 count = static_cast<i64>(ids[g].size()), stride = pad(count, 512);
      const Address table = storage_.at + at * (64 * tiles + 8);
      refs_[g] = {
          source_.at + at * 4 * d, table,          table + 32 * tiles * stride, table + 64 * tiles * stride, table + (64 * tiles + 4) * stride,
          centre_.at + 8 * d * g,  1.0 / ref.unit, static_cast<i32>(count),     static_cast<i32>(stride),    static_cast<i32>(d),
          static_cast<i32>(tiles)};
      at += stride;
    }
    first_error_ = centre_.at + 8 * d * groups;
    parallel_for(groups, 1, threads, [&](i64 lo, i64 hi, int) {
      for (i64 g = lo; g < hi; ++g) {
        float* rows = source_.as<float>() + (refs_[g].raw - source_.at) / 4;
        std::vector<double> low(d, kInf), high(d, -kInf);
        for (i64 i = 0; i < refs_[g].size; ++i) {
          const u32 id = ids[g][i];
          const i64 idx = ref.index ? ref.index[id] : id;
          float* row = rows + i * d;
          std::memcpy(row, static_cast<const u8*>(ref.data) + idx * ref.row_stride, 4 * d);
          for (i64 h = 0; h < d; ++h) {
            low[h] = std::min(low[h], static_cast<double>(row[h]));
            high[h] = std::max(high[h], static_cast<double>(row[h]));
          }
        }
        double radius = 0.0;
        for (i64 h = 0; h < d; ++h) {
          center[g * d + h] = (low[h] + high[h]) * 0.5;
          radius = std::max(radius, (high[h] - low[h]) * 0.5);
        }
        // The largest power-of-two magnification that still encloses this
        // reference box. Queries outside it retain their clipping residual.
        const int shift = radius > 0.0 ? std::ilogb(ref.unit / radius) : 0;
        scale_[g] = std::ldexp(refs_[g].inv, shift);
      }
    });
    room_ = std::min({Gpu::grid_rows(32), kPage / (4 * d), kSlab / (most / 64 * 4)}) / 256 * 256;
    if (!room_) return;
    raw_ = Memory(gpu, 4 * d * room_, true);
    result_ = Memory(gpu, 4 * room_, true);
    codes_ = Memory(gpu, (32 * tiles + 8) * room_, false);
    partial_ = Memory(gpu, room_ * (most / 64) * 4, false);
    Gpu::check(gpu.upload(source_.at, source_.host, 4 * d * sum, stream_));
    Gpu::check(gpu.upload(centre_.at, centre_.host, (d + 1) * 8 * groups, stream_));
    for (i64 g = 0; g < groups; ++g) {
      Points r = refs_[g];
      r.inv = scale_[g];
      Address err = first_error_ + g * 4;
      void* args[] = {&r, &err};
      gpu.run(Gpu::kIntPack, stream_, r.stride / 64, 1, 0, args);
    }
    Gpu::check(gpu.wait(stream_));
  }
  bool run(const Source& query, const Lists& ids, const Lists& queries, const u32* other, u16* cell, int threads) {
    if (!room_) return false;
    gpu_.attach();
    std::vector<u32> order(room_);
    const i64 groups = static_cast<i64>(ids.size()), d = query.d, tiles = (d + 31) / 32;
    std::vector<Slice> slices;
    for (i64 g = 0, j = 0; g < groups;) {
      i64 rows = 0;
      slices.clear();
      while (g < groups && rows < room_) {
        const i64 have = static_cast<i64>(queries[g].size()), take = std::min(have - j, room_ - rows);
        if (take) {
          slices.push_back({g, j, take, rows});
          std::copy_n(queries[g].data() + j, take, order.data() + rows);
          rows += take;
          j += take;
        }
        if (j == have) {
          ++g;
          j = 0;
        }
      }
      if (!rows) break;
      parallel_for(rows, 256, threads, [&](i64 a, i64 b, int) {
        for (i64 t = a; t < b; ++t) {
          const i64 id = query.index ? query.index[order[t]] : order[t];
          std::memcpy(raw_.as<float>() + t * d, static_cast<const u8*>(query.data) + id * query.row_stride, 4 * d);
        }
      });
      Gpu::check(gpu_.upload(raw_.at, raw_.host, rows * 4 * d, stream_));
      for (const auto& s : slices) {
        Points r = refs_[s.group];
        Points q = {raw_.at + s.first * d * 4,
                    codes_.at,
                    0,
                    codes_.at + 32 * tiles * room_,
                    codes_.at + (32 * tiles + 4) * room_,
                    r.origin,
                    scale_[s.group],
                    static_cast<i32>(s.count),
                    static_cast<i32>(room_),
                    r.d,
                    r.tiles};
        Address err = first_error_ + s.group * 4, none = 0, answer = result_.at + 4 * s.first;
        void* pack[] = {&q, &none};
        gpu_.run(Gpu::kIntPack, stream_, pad(q.size, 256) / 64, 1, 0, pack);
        q.inv = r.inv;
        void* search[] = {&q, &r, &partial_.at};
        gpu_.run(Gpu::kIntStripe, stream_, r.stride / 512, (q.size + 31) / 32, 0, search);
        void* settle[] = {&q, &r, &partial_.at, &err, &answer, &none};
        gpu_.run(Gpu::kIntSettle, stream_, (q.size + 7) / 8, 1, 0, settle);
      }
      Gpu::check(gpu_.download(result_.host, result_.at, 4 * rows, stream_));
      Gpu::check(gpu_.wait(stream_));
      for (const auto& s : slices) {
        const auto& list = ids[s.group];
        for (i64 i = s.first; i < s.first + s.count; ++i) {
          const u32 id = result_.as<u32>()[i];
          if (id >= list.size()) throw std::logic_error("Empty certified candidate set.");
          cell[other[order[i]]] = static_cast<u16>(list[id]);
        }
      }
    }
    ++gpu_tally[0];
    return true;
  }

 private:
  Gpu& gpu_;
  detail::Queue stream_;
  std::vector<Points> refs_;
  std::vector<double> scale_;
  Memory source_, centre_, storage_, raw_, codes_, partial_, result_;
  Address first_error_ = 0;
  i64 room_ = 0;
};
}  // namespace integer

namespace neighbours {
using Address = detail::Driver::Address;
using Remote = detail::Remote;
struct Sites {
  Address data, origin, spread, digits, other, bias, norm, error;
  int n, stride, d, blocks;
  double inverse;
};
struct Page {
  int first, count, k, room;
  Address top, bar, ids, found;
};

template <class Sink>
bool run(Gpu& gpu, const Source& sites, const Ranking* want, int wants, int threads, Sink& sink) {
  if (sites.n > 65536 || sites.d > 128 || sites.d <= 0 || sites.unit <= std::ldexp(1., -1000) || sites.unit >= std::ldexp(1., 1000)) return false;
  const i64 n = sites.n, d = sites.d, stride = (n + 127) / 128 * 128;
  const i64 chunk = std::min<i64>(stride, 1 << 14), blocks = (d + 31) / 32, room = 512;
  const i64 k = want[0].k;
  for (int w = 0; w < wants; ++w) {
    if (k > room || want[w].k != k || want[w].ref_spread != want[w].query_spread || k * 64 >= n) return false;
  }
  detail::Queue stream(gpu);
  Remote raw(gpu, n * d * 8, true), origin(gpu, d * 8, true), spread(gpu, n * 8, true), digits(gpu, stride * blocks * 64, false),
      other(gpu, stride * blocks * 64, false), bias(gpu, stride * 4, false), norm(gpu, stride * 8, false), failed(gpu, 4, true),
      error(gpu, (stride + 1) * 4, false);
  Remote top(gpu, chunk * (stride / 64) * 4, false), bar(gpu, chunk * 4, false), ids(gpu, chunk * room * 4, false), found(gpu, chunk * 4, true);
  Remote chosen(gpu, chunk * k * 4, true), distance(gpu, chunk * k * 8, true);
  Sites x{raw.at,
          origin.at,
          0,
          digits.at,
          other.at,
          bias.at,
          norm.at,
          error.at,
          static_cast<int>(n),
          static_cast<int>(stride),
          static_cast<int>(d),
          static_cast<int>(blocks),
          1.0 / sites.unit};
  parallel_for(n, 256, threads, [&](i64 a, i64 b, int) {
    for (i64 i = a; i < b; ++i) load_raw(sites, i, raw.as<double>() + i * d);
  });
  std::memcpy(origin.host, sites.origin, d * 8);
  *failed.as<u32>() = 0u;
  for (Remote* r : {&raw, &origin, &failed}) {
    const i64 bytes = r == &raw ? n * d * 8 : r == &origin ? d * 8 : 4;
    Gpu::check(gpu.upload(r->at, r->host, bytes, stream));
  }
  Gpu::check(gpu.upload(error.at + stride * 4, failed.host, 4, stream));
  for (int w = 0; w < wants; ++w) {
    x.spread = want[w].ref_spread ? spread.at : 0;
    if (x.spread) {
      std::memcpy(spread.host, want[w].ref_spread, 8 * n);
      Gpu::check(gpu.upload(spread.at, spread.host, 8 * n, stream));
    }
    void* prep[] = {&x, &failed.at};
    gpu.run(Gpu::kDigits, stream, stride / 64, 1, 0, prep);
    Gpu::check(gpu.download(failed.host, failed.at, 4, stream));
    Gpu::check(gpu.wait(stream));
    if (*failed.as<u32>()) return false;
    for (i64 i = 0; i < n; i += chunk) {
      const i64 rows = std::min(n - i, chunk);
      Page q{static_cast<int>(i), static_cast<int>(rows), static_cast<int>(k), static_cast<int>(room), top.at, bar.at, ids.at, found.at};
      void* args[] = {&x, &q};
      gpu.run(Gpu::kStripeBest, stream, stride / 64, (rows + 127) / 128, 0, args);
      gpu.run(Gpu::kStripeKth, stream, rows, 1, 0, args);
      gpu.run(Gpu::kStripeEmit, stream, stride / 64, (rows + 127) / 128, 0, args);
      void* refine[] = {&raw.at, &x.spread, &x.d, &x.inverse, &ids.at, &found.at, &q.first, &q.room, &q.k, &chosen.at, &distance.at};
      gpu.run(Gpu::kRefine, stream, rows, 1, 0, refine);
      for (Remote* r : {&chosen, &distance, &found}) {
        const i64 bytes = r == &chosen ? rows * k * 4 : r == &distance ? rows * k * 8 : rows * 4;
        Gpu::check(gpu.download(r->host, r->at, bytes, stream));
      }
      Gpu::check(gpu.wait(stream));
      i64 miss = 0;
      for (i64 j = 0; j < rows; ++j) {
        const auto num = found.as<u32>()[j];
        miss += (num < k || num > room);
      }
      if (miss) return false;
      parallel_for(rows, 64, threads, [&](i64 a, i64 b, int) {
        for (i64 j = a; j < b; ++j) sink(w, i + j, chosen.as<u32>() + j * k, distance.as<double>() + j * k, k);
      });
    }
  }
  ++gpu_tally[0];
  return true;
}
}  // namespace neighbours

// The search of Nearest on the device.
class NearestRemote {
 public:
  NearestRemote(const Source& ref, const Source& query, const Ranking* want, int wants, int threads)
      : ref_(ref), query_(query), same_(&ref == &query), wants_(wants), threads_(threads), n_((ref.n + 255) / 256 * 256) {
    std::copy_n(want, wants, want_);
    for (int w = 0; w < wants; ++w) most_ = std::max(most_, want[w].k);
  }

  // Calls the sink of Nearest::run. False when the processor should do it all:
  // it may then have been called for some queries, with the same answers.
  template <class Sink>
  bool run(Gpu& gpu, Sink&& sink) {
    // A radix histogram and two counters stay live. The per-set minima
    // and the (key, id) pairs use the same remainder in succession.
    const i64 words = gpu.block_bytes() / static_cast<i64>(sizeof(u32)) - kTally;
    if (most_ > words / 2) return false;
    parts_ = std::max<i64>(1, (2 * most_ + 255) / 256);
    if (256 * parts_ > words) return false;
    room_ = std::min(4 * most_ + 512, words / 2);
    std::lock_guard<std::mutex> guard(gpu.turn);
    gpu.attach();
    bool fits = send_references(gpu);
    if (fits && most_ == 1 && !same_) {
      // One answer per query, but for near ties: those get a list as well.
      fits = pass<true>(gpu, nullptr, query_.n, sink);
      if (fits && !near_.empty()) fits = pass<false>(gpu, near_.data(), static_cast<i64>(near_.size()), sink);
    } else if (fits) {
      fits = pass<false>(gpu, nullptr, query_.n, sink);
    }
    ++gpu_tally[fits ? 0 : 1];
    gpu_tally[2] += static_cast<i64>(near_.size());
    gpu_tally[3] += over_;
    return fits;
  }

 private:
  static constexpr i64 kTally = 256 + 2;
  static constexpr i64 kProducts = i64{1} << 26;    // bytes of scratch per slot (64 MiB)
  static constexpr i64 kSend = i64{1} << 24;        // bytes per transfer

  struct Slot {
    void* stream = nullptr;
    detail::Remote row, margin, work, id, found;
    i64 first = 0, count = 0;
    const u32* list = nullptr;
    i64 query(i64 q) const { return list ? static_cast<i64>(list[q]) : first + q; }
  };
  struct Hand {
    Gauge gauge;
    bool ready = false;
    std::vector<std::pair<double, u32>> exact;
    std::vector<u32> id;
    std::vector<double> dist;
  };

  // Every query, or the listed ones, in batches that the device and the
  // processor work on in turn.
  template <bool kOne, class Sink>
  bool pass(Gpu& gpu, const u32* list, i64 total, Sink& sink) {
    const i64 d = ref_.d, room = kOne ? 1 : room_;
    // Queries per batch: what one transfer holds, and the products.
    i64 rows = std::min(total, kSend / 4 / std::max(d, room * wants_));
    const i64 work_row = (kOne ? (n_ / 256) * 3 : n_) * 4;
    rows = std::min(rows, kProducts / std::max<i64>(1, work_row));
    rows = std::min(Gpu::grid_rows(64), std::max<i64>(1, (rows + 255) / 256) * 256);
    Slot slot[2];
    for (int s = 0; s < 2; ++s) {
      slot[s].stream = gpu.streams[s];
      slot[s].margin = detail::Remote(gpu, static_cast<std::size_t>(rows * wants_) * 4, true);
      if (!same_) slot[s].row = detail::Remote(gpu, static_cast<std::size_t>(rows * d) * 4, true);
      slot[s].work = detail::Remote(gpu, static_cast<std::size_t>(rows * (kOne ? n_ / 256 * 3 : n_)) * 4, false);
      slot[s].id = detail::Remote(gpu, static_cast<std::size_t>(rows * room * wants_) * 4, true);
      if (!kOne) slot[s].found = detail::Remote(gpu, static_cast<std::size_t>(rows * wants_) * 4, true);
    }
    std::vector<Hand> hand(static_cast<std::size_t>(threads_));
    bool fits = true;
    const auto collect = [&](Slot& s) {
      if (!s.count) return;
      Gpu::check(gpu.wait(s.stream));
      if (fits) settle<kOne>(s, rows, room, hand, sink);
      s.count = 0;
      // Ties by the thousand are the business of the processor.
      if (8 * over_ > s.first + rows + 1024) fits = false;
    };
    for (i64 first = 0, turn = 0; first < total && fits; first += rows, ++turn) {
      Slot& s = slot[turn % 2];
      collect(s);
      if (!fits) break;
      s.first = first;
      s.list = list ? list + first : nullptr;
      s.count = std::min(rows, total - first);
      if (send_queries(gpu, s, rows)) {
        launch<kOne>(gpu, s, rows, room);
      } else {
        fits = false;
        s.count = 0;
      }
    }
    for (Slot& s : slot) collect(s);
    return fits;
  }

  // The queries of a batch, coordinate after coordinate, `stride` rows apart.
  void lay_out(const Slot& s, float* out, i64 stride, double* square) const {
    constexpr i64 kSide = 16;  // rows turned at once: one cache line of the result
    const i64 d = ref_.d;
    parallel_for(s.count, kBatch * std::max<i64>(1, 1024 / d), threads_, [&](i64 lo, i64 hi, int) {
      std::vector<double> x(static_cast<std::size_t>(kBatch * d));
      std::vector<float> y(static_cast<std::size_t>(kSide * d));
      for (i64 a = lo; a < hi; a += kBatch) {
        const i64 have = std::min(kBatch, hi - a);
        load_rows(query_, have, [&](i64 t) { return s.query(a + t); }, x.data());
        for (i64 g = 0; g < have; g += kSide) {
          const i64 wide = std::min(kSide, have - g);
          for (i64 t = 0; t < wide; ++t) {
            const double* row = x.data() + (g + t) * d;
            square[a + g + t] = squared_norm(row, d);
            for (i64 h = 0; h < d; ++h) y[static_cast<std::size_t>(h * kSide + t)] = static_cast<float>(row[h]);
          }
          for (i64 h = 0; h < d; ++h) std::copy_n(y.data() + h * kSide, wide, out + h * stride + a + g);
        }
      }
    });
  }

  // The table of references, a pageful at a time. False beyond the range of binary32.
  bool send_references(Gpu& gpu) {
    const i64 d = ref_.d, n = ref_.n;
    std::size_t left = 0, all = 0;
    Gpu::check(gpu.memory(&left, &all));
    if (static_cast<double>(left) < 4.0 * static_cast<double>(n_) * static_cast<double>(d + 2) + 3.0 * static_cast<double>(kProducts) + 1e8) return false;
    table_ = detail::Remote(gpu, static_cast<std::size_t>(n_ * d) * 4, false);
    square_.reset(n);
    // Coordinates [h, h + wide) of all rows at a time keep the host's share small.
    const i64 wide = std::max<i64>(1, std::min(d, kSend / (4 * n_)));
    detail::Remote page(gpu, static_cast<std::size_t>(n_ * wide) * 4, true);
    for (i64 h0 = 0; h0 < d; h0 += wide) {
      const i64 have = std::min(wide, d - h0);
      float* out = page.as<float>();
      parallel_for(n, std::max<i64>(16, 65536 / d), threads_, [&](i64 a, i64 b, int) {
        std::vector<double> x(static_cast<std::size_t>(d));
        for (i64 i = a; i < b; ++i) {
          load_normalized(ref_, i, x.data());
          if (!h0) square_[i] = squared_norm(x.data(), d);
          for (i64 h = 0; h < have; ++h) out[h * n_ + i] = static_cast<float>(x[static_cast<std::size_t>(h0 + h)]);
        }
      });
      for (i64 h = 0; h < have; ++h) std::fill(out + h * n_ + n, out + (h + 1) * n_, 0.0f);
      Gpu::check(gpu.upload(table_.at + static_cast<std::size_t>(h0 * n_) * 4, out, static_cast<std::size_t>(have * n_) * 4, gpu.streams[0]));
      Gpu::check(gpu.wait(gpu.streams[0]));
    }
    // The bounds of Filter::pack_references, over all references at once.
    constexpr double u = 1.0 / (1 << 24);
    const double steps = static_cast<double>(d + 4);
    double top = 0.0;
    for (i64 i = 0; i < n; ++i) top = std::max(top, square_[i]);
    slope_ = 2.0 * u * steps * std::sqrt(top) + kFloatMin;
    for (int w = 0; w < wants_; ++w) {
      bias_[w] = detail::Remote(gpu, static_cast<std::size_t>(n_) * 4, true);
      float* out = bias_[w].as<float>();
      double half = 0.0;
      for (i64 i = 0; i < n; ++i) {
        const double v = 0.5 * (square_[i] + (want_[w].ref_spread ? want_[w].ref_spread[i] : 0.0));
        half = std::max(half, v);
        out[i] = static_cast<float>(v);
      }
      std::fill(out + n, out + n_, 3.4e38f);
      if (!(half < 1e30)) return false;
      base_[w] = 4.0 * u * half + steps * kFloatMin;
      Gpu::check(gpu.upload(bias_[w].at, out, static_cast<std::size_t>(n_) * 4, gpu.streams[0]));
    }
    Gpu::check(gpu.wait(gpu.streams[0]));
    return true;
  }

  // The queries of a batch and twice the error of their scores.
  bool send_queries(Gpu& gpu, Slot& s, i64 rows) {
    const i64 d = ref_.d, count = s.count;
    std::vector<double> own(static_cast<std::size_t>(count));
    if (same_) {
      std::copy_n(square_.data() + s.first, count, own.data());
    } else {
      float* out = s.row.as<float>();
      if (count < rows) std::fill_n(out, rows * d, 0.0f);
      lay_out(s, out, rows, own.data());
      Gpu::check(gpu.upload(s.row.at, out, static_cast<std::size_t>(rows * d) * 4, s.stream));
    }
    bool finite = true;
    float* margin = s.margin.as<float>();
    for (int w = 0; w < wants_; ++w) {
      for (i64 q = 0; q < count; ++q) {
        const double square = own[static_cast<std::size_t>(q)], all = square + (want_[w].query_spread ? want_[w].query_spread[s.query(q)] : 0.0);
        finite = finite && all < 1e30;
        const double wide = (slope_ * std::sqrt(square) + base_[w] + 2.0 * kEps * static_cast<double>(d + 4) * all) * 1.001;
        margin[w * rows + q] = detail::round_up(2.001 * wide);
      }
    }
    Gpu::check(gpu.upload(s.margin.at, margin, static_cast<std::size_t>(rows * wants_) * 4, s.stream));
    return finite;
  }

  template <bool kOne>
  void launch(Gpu& gpu, Slot& s, i64 rows, i64 room) {
    const i64 count = s.count;
    int d = static_cast<int>(ref_.d), n = static_cast<int>(ref_.n), queries = static_cast<int>(count);
    long long wide = n_, stride = same_ ? n_ : rows;
    auto from = same_ ? table_.at + static_cast<std::size_t>(s.first) * 4 : s.row.at;
    const unsigned across = static_cast<unsigned>(n_ / 256), down = static_cast<unsigned>((count + 63) / 64);
    if (kOne) {
      void* a[] = {&from, &stride, &table_.at, &bias_[0].at, &wide, &n, &d, &s.work.at};
      gpu.run(Gpu::kClosest, s.stream, across, down, 0, a);
      int columns = static_cast<int>(across);
      void* b[] = {&s.work.at, &columns, &queries, &s.margin.at, &s.id.at};
      gpu.run(Gpu::kDecide, s.stream, static_cast<unsigned>((count + 255) / 256), 1, 0, b);
      Gpu::check(gpu.download(s.id.host, s.id.at, static_cast<std::size_t>(count) * 4, s.stream));
      return;
    }
    // Twice as many sets as neighbours wanted give a bar close to the final one.
    const i64 parts = parts_;
    void* a[] = {&from, &stride, &table_.at, &wide, &d, &s.work.at};
    gpu.run(Gpu::kProducts, s.stream, across, down, 0, a);
    for (int w = 0; w < wants_; ++w) {
      int self = same_ ? static_cast<int>(s.first) : -1, k = static_cast<int>(want_[w].k), p = static_cast<int>(parts), r = static_cast<int>(room);
      auto margin = s.margin.at + static_cast<std::size_t>(w * rows) * 4, id = s.id.at + static_cast<std::size_t>(w * rows * room) * 4;
      auto found = s.found.at + static_cast<std::size_t>(w * rows) * 4;
      void* b[] = {&s.work.at, &bias_[w].at, &wide, &n, &margin, &self, &k, &p, &r, &id, &found};
      const unsigned shared = static_cast<unsigned>(sizeof(u32) * (kTally + std::max<i64>(256 * parts, 2 * room)));
      gpu.run(Gpu::kCandidates, s.stream, static_cast<unsigned>(count), 1, shared, b);
      Gpu::check(gpu.download(s.id.as<u32>() + w * rows * room, id, static_cast<std::size_t>(count * room) * 4, s.stream));
      Gpu::check(gpu.download(s.found.as<u32>() + w * rows, found, static_cast<std::size_t>(count) * 4, s.stream));
    }
  }

  // Measure what the device proposed. A list that ran over is replaced by all
  // references.
  template <bool kOne, class Sink>
  void settle(const Slot& s, i64 rows, i64 room, std::vector<Hand>& hand, Sink& sink) {
    const u32* listed = s.id.as<u32>();
    if (kOne) {
      for (i64 q = 0; q < s.count; ++q) {
        if (listed[q] >> 31) near_.push_back(static_cast<u32>(s.query(q)));
      }
    } else {
      for (int w = 0; w < wants_; ++w) {
        for (i64 q = 0; q < s.count; ++q) over_ += s.found.as<u32>()[w * rows + q] > static_cast<u32>(room);
      }
    }
    parallel_for(s.count, 64, threads_, [&](i64 a, i64 b, int slot) {
      Hand& h = hand[static_cast<std::size_t>(slot)];
      if (!h.ready) h.gauge = Gauge(query_, ref_);
      h.ready = true;
      for (i64 q = a; q < b && kOne && want_[0].measured; ++q) {
        h.gauge.await(s.query(q));
        h.gauge.expect(listed[q] & 0x7fffffffu);
      }
      for (i64 q = a; q < b; ++q) {
        if (kOne && listed[q] >> 31) continue;
        const u32 i = static_cast<u32>(s.query(q));
        if (kOne && !want_[0].measured) {
          sink(0, static_cast<i64>(i), listed + q, nullptr, i64{1});
          continue;
        }
        for (int w = 0; w < wants_; ++w) {
          const i64 count = kOne ? 1 : static_cast<i64>(s.found.as<u32>()[w * rows + q]);
          measure(w, i, count > room ? ref_.n : count, count > room, listed + (w * rows + q) * room, h);
          sink(w, static_cast<i64>(i), h.id.data(), h.dist.data(), static_cast<i64>(h.id.size()));
        }
      }
    });
  }

  void measure(int w, u32 i, i64 count, bool all, const u32* id, Hand& h) const {
    const double* rs = want_[w].ref_spread;
    const double qs = want_[w].query_spread ? want_[w].query_spread[i] : 0.0;
    h.gauge.stand(i);
    h.exact.clear();
    for (i64 p = 0; p < count; ++p) {
      const u32 j = all ? static_cast<u32>(p) : id[p];
      if (all && same_ && j == i) continue;
      if (!all && p + 8 < count) h.gauge.expect(id[p + 8]);
      h.exact.emplace_back(h.gauge(j) + (rs ? qs + rs[j] : qs), j);
    }
    const i64 k = std::min(want_[w].k, static_cast<i64>(h.exact.size()));
    if (static_cast<i64>(h.exact.size()) > k) std::nth_element(h.exact.begin(), h.exact.begin() + k, h.exact.end());
    std::sort(h.exact.begin(), h.exact.begin() + k);
    h.id.resize(static_cast<std::size_t>(k));
    h.dist.resize(static_cast<std::size_t>(k));
    for (i64 c = 0; c < k; ++c) {
      h.id[static_cast<std::size_t>(c)] = h.exact[static_cast<std::size_t>(c)].second;
      h.dist[static_cast<std::size_t>(c)] = h.exact[static_cast<std::size_t>(c)].first;
    }
  }

  const Source& ref_;
  const Source& query_;
  bool same_;
  int wants_, threads_;
  Ranking want_[2];
  i64 room_ = 0, parts_ = 0;
  i64 n_, most_ = 0, over_ = 0;  // queries whose list ran over
  std::vector<u32> near_;        // queries whose nearest reference is not certain
  detail::Remote table_, bias_[2];
  Buffer<double> square_;
  double slope_ = 0.0, base_[2] = {0.0, 0.0};
};

// The k nearest references of every query: on the device if one is asked for
// and the work is worth it. The answer is the same.
template <class Sink>
void nearest(const Source& ref, const Source& query, const Ranking* want, int wants, int threads, Sink&& sink, bool grouped = false) {
  if (ref.device && (grouped || gpu_pays(static_cast<double>(ref.n) * static_cast<double>(query.n) * static_cast<double>(ref.d)))) {
    Gpu* gpu = Gpu::get();
    if (gpu) {
      try {
        if (gpu->matrix_ops() && wants == 1 && want[0].k == 1 && &ref != &query && !want[0].ref_spread && !want[0].query_spread &&
            (want[0].measured || ref.n * ref.d * 4 >= (i64{1} << 24) / 2) && integer::run(*gpu, ref, query, threads, sink, want[0].measured))
          return;
        if (gpu->matrix_ops() && &query == &ref && neighbours::run(*gpu, ref, want, wants, threads, sink)) return;
        if (NearestRemote(ref, query, want, wants, threads).run(*gpu, sink)) return;
      } catch (const std::bad_alloc&) {  // the device is full
      }
    }
  }
  Nearest(ref, query, want, wants, threads).run(sink);
}

}  // namespace fissure
