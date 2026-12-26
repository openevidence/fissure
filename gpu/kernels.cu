// Candidate neighbours on a CUDA device. Tables lie coordinate after coordinate:
// value h of row i is at h * rows + i. Row counts are padded to multiples of 256.
//
// A score is x . y - bias(y); references with the highest scores are nearest.
// Scores carry a rounding error; `margin` is twice its bound, so whatever lies
// within the margin of the k-th best score is handed back to be measured.
typedef unsigned int u32;

// k-th smallest of `count` keys in shared memory, eight bits at a time, by all 256 threads.
static __device__ u32 smallest(const u32* key, int count, int k, u32* tally) {
  const int me = threadIdx.x;
  u32 found = 0;
  int before = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    tally[me] = 0;
    __syncthreads();
    for (int i = me; i < count; i += 256) {
      if (shift == 24 || key[i] >> (shift + 8) == found) atomicAdd(&tally[key[i] >> shift & 255u], 1u);
    }
    __syncthreads();
    int c = 0;
    while (c < 255 && before + (int)tally[c] < k) before += tally[c++];
    found = found << 8 | (u32)c;
    __syncthreads();
  }
  return found;
}

#ifdef FISSURE_MATRIX_PRODUCT
// Integer distance search on a common translation of the raw input.
namespace integer {
using I = unsigned int;
struct Points {
  float* raw;
  int2* code;
  int* words;
  int* norm;
  float* error;
  const double* origin;
  double inv;
  int size, stride, d, tiles;
};
static __device__ __forceinline__ int low(int k) { return k & 255; }
static __device__ __forceinline__ int load_packed(const int* p) { return low(p[0]) | (low(p[1]) << 8) | (low(p[2]) << 16) | (low(p[3]) << 24); }
static __device__ __forceinline__ int add4(int a, int b, int c) {
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(c) : "r"(a), "r"(b), "r"(c));
  return c;
}
static __device__ __forceinline__ void mul(int (&s)[4], const int2& a, const int2& b, const int2& c) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+r"(s[0]), "+r"(s[1]), "+r"(s[2]), "+r"(s[3])
      : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(c.x), "r"(c.y));
}
}  // namespace integer

extern "C" __global__ void int_pack(integer::Points x, u32* max_error) {
  using namespace integer;
  const int thread = 256 * blockIdx.x + threadIdx.x;
  const int i = thread / 4, lane = thread % 4;
  const int h0 = lane * 4;
  int sq = 0;
  float error = 0.0f;
  for (int m = 0; m < x.tiles; ++m) {
    int v[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int h = m * 32 + h0 + (c / 4) * 16 + c % 4;
      double z = 0.0;
      if (i < x.size && h < x.d) {
        const double t = __dsub_rn((double)x.raw[i * x.d + h], x.origin[h]);
        z = __dmul_rn(__dmul_rn(t, x.inv), 127.0);
      }
      v[c] = __double2int_rn(fmax(-127.0, fmin(127.0, z)));
      const float e = __double2float_ru(fabs(z - (double)v[c]));
      error = __fadd_ru(error, __fmul_ru(e, e));
    }
    const int a = load_packed(v), b = load_packed(v + 4);
    sq = add4(a, a, add4(b, b, sq));
    x.code[m * x.stride * 4 + thread] = make_int2(a, b);
    if (x.words) {
      x.words[(8 * m + lane) * x.stride + i] = a;
      x.words[(8 * m + lane + 4) * x.stride + i] = b;
    }
  }
  for (int k = 2; k; k >>= 1) {
    sq += __shfl_down_sync(0xffffffffu, sq, k, 4);
    error = __fadd_ru(error, __shfl_down_sync(0xffffffffu, error, k, 4));
  }
  if (!lane) {
    x.norm[i] = i < x.size ? sq : (1 << 30);
    x.error[i] = __fsqrt_ru(error);
    if (max_error) atomicMax(max_error, __float_as_uint(x.error[i]));
  }
}

// A warp holds the 32 x 64 scores of one stripe. A block gives each of
// those queries the eight stripe maxima for 512 consecutive references.
extern "C" __global__ void int_stripe(integer::Points q, integer::Points r, int* partial) {
  using namespace integer;
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const int q0 = blockIdx.y * 32, r0 = blockIdx.x * 512 + warp * 64;
  const int b[2] = {-(r.norm[r0 + lane] >> 1), -(r.norm[r0 + lane + 32] >> 1)};
  int s[2][8][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
      for (int a = 0; a < 4; ++a) s[i][j][a] = __shfl_sync(0xffffffffu, b[j / 4], 8 * (j % 4) + 2 * (lane % 4) + a % 2);
    }
  }
  for (int m = 0; m < q.tiles; ++m) {
    const int2 *u = q.code + 4 * (m * q.stride + q0) + lane, *v = r.code + 4 * (m * r.stride + r0) + lane;
    int2 a[4], b[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) a[j] = u[j * 32];
#pragma unroll
    for (int j = 0; j < 8; ++j) b[j] = v[j * 32];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int j = 0; j < 8; ++j) mul(s[i][j], a[2 * i], a[2 * i + 1], b[j]);
    }
  }
  __shared__ int out[8][33];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int best = -(1 << 30);
#pragma unroll
    for (int j = 0; j < 8; ++j) best = max(best, max(s[i / 2][j][2 * (i % 2)], s[i / 2][j][2 * (i % 2) + 1]));
    best = max(best, __shfl_down_sync(0xffffffffu, best, 2, 4));
    best = max(best, __shfl_down_sync(0xffffffffu, best, 1, 4));
    if (!(lane & 3)) out[warp][i * 8 + lane / 4] = best;
  }
  __syncthreads();
  partial[(q0 + t / 8) * (r.stride / 64) + blockIdx.x * 8 + t % 8] = out[t % 8][t / 8];
}

// Exact twin of the 16-lane, fused CPU distance to one site.
static __device__ __forceinline__ double raw_distance(const integer::Points& q, const integer::Points& r, int i, int j, int lane) {
  double s = 0.0;
  for (int h = lane % 16; h < q.d; h += 16) {
    const double gap = __dmul_rn(__dsub_rn((double)q.raw[i * q.d + h], (double)r.raw[j * r.d + h]), q.inv);
    s = __fma_rn(gap, gap, s);
  }
  for (int w = 8; w; w >>= 1) s = __dadd_rn(s, __shfl_down_sync(0xffffffffu, s, w, 16));
  return s;
}

// Translation to signed bytes, the raw metric and the spread coordinates.
// Each reported residual includes clipping. Both reconstructed coordinate
// vectors and both spread coordinates are at most 128 sqrt(d) in length.
// The longest relative rounding path is d fused terms, 4 levels of the
// horizontal tree and 12 elementary operations for the two gauges. Twice
// the binary64 unit roundoff per step bounds gamma for supported lengths.
static __device__ __forceinline__ double enclosure(int d, float one, float two) {
  const double residual = __dadd_ru((double)one, (double)two);
  const double radius = __dadd_ru(residual, (4.0 * 128.0) * __dsqrt_ru((double)d));
  return __dadd_ru(residual, __dmul_ru((d + 4 + 12) * (1.0 / (1ull << 52)), radius));
}

extern "C" __global__ void int_settle(integer::Points q, integer::Points r, const int* part, const float* max_error, u32* id, double* distance) {
  using namespace integer;
  const int i = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (i >= q.size) return;
  const int pieces = r.stride / 64;
  part += i * pieces;
  int high = -(1 << 30);
  for (int b = lane; b < pieces; b += 32) high = max(high, part[b]);
  for (int k = 16; k; k >>= 1) high = max(high, __shfl_xor_sync(0xffffffffu, high, k));
  const int norm = q.norm[i];
  // Translate quantization errors up to the scale of the raw gauge. The
  // guard covers rounding of translation, the input unit and the d FMAs.
  const double bound = enclosure(q.d, q.error[i], max_error[0]);
  const double width = __dadd_ru(__dsqrt_ru((double)(norm - 2 * high + 1)), 2.0 * bound);
  const double threshold = __dsub_rd((double)norm, __dmul_ru(width, width)) * 0.5;
  const int bar = threshold > -(1 << 30) ? __double2int_rd(threshold) : -(1 << 30);
  double best = __longlong_as_double(0x7ff0000000000000LL);
  int chosen = -1;
  const int2* needle = q.code + i * 4;
  for (int b = 0; b < pieces; b += 32) {
    const int h = (b + lane < pieces ? part[b + lane] : -(1 << 30));
    u32 open = __ballot_sync(0xffffffffu, b + lane < pieces && h >= bar);
    while (open) {
      const int k = b + __ffs(open) - 1;
      open &= open - 1;
      int j = 64 * k + lane;
      int l = -(r.norm[j] >> 1), p = -(r.norm[j + 32] >> 1);
      for (int m = 0; m < q.tiles; ++m) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int2 a = needle[m * q.stride * 4 + u];
          const int* other = r.words + (8 * m + u) * r.stride + j;
          l = add4(a.x, other[0], l);
          l = add4(a.y, other[4 * r.stride], l);
          p = add4(a.x, other[32], p);
          p = add4(a.y, other[4 * r.stride + 32], p);
        }
      }
      for (int odd = 0; odd < 2; ++odd) {
        u32 cand = __ballot_sync(0xffffffffu, j + odd * 32 < r.size && (odd ? p : l) >= bar);
        while (cand) {
          const int x = __ffs(cand) - 1;
          cand &= cand - 1;
          const int y = cand ? __ffs(cand) - 1 : x;
          cand &= cand - 1;
          const int j = 64 * k + odd * 32 + (lane < 16 ? x : y);
          const double z = raw_distance(q, r, i, j, lane);
          if (z < best || (z == best && j < chosen)) {
            best = z;
            chosen = j;
          }
        }
      }
    }
  }
  double second = __shfl_sync(0xffffffffu, best, 16);
  int alt = __shfl_sync(0xffffffffu, chosen, 16);
  if (!lane) {
    if (second < best || (second == best && alt < chosen)) {
      chosen = alt;
      best = second;
    }
    if (distance) distance[i] = best;
    id[i] = (u32)chosen;
  }
}

// Final ranking on the graph sites. The pilot filter has already listed
// every plausible neighbour. Each half warp measures one of them with the
// same sequence of sixteen fused lanes and four additions as the host.
extern "C" __global__ void refine(const double* raw, const double* spread, int d, double inverse, const u32* rows, u32* found, int first, int room,
                                  int k, u32* chosen, double* distance) {
  __shared__ u32 ids[512];
  __shared__ double key[512];
  const int q = blockIdx.x, t = threadIdx.x, lane = t & 15;
  const u32 n = found[q];
  if (n > 512 || n > (u32)room) {
    if (!t) found[q] = room + 1;
    return;
  }
  const double* x = raw + (long)(first + q) * d;
  const int size = n <= 128 ? 128 : (n <= 256 ? 256 : 512);
  for (int h = t; h < size; h += 256) {
    ids[h] = 0xffffffffu;
    key[h] = __longlong_as_double(0x7ff0000000000000LL);
  }
  __syncthreads();
  const int end = ((int)n + 15) & -16;
  for (int i = t / 16; i < end; i += 16) {
    const u32 col = i < (int)n ? rows[(long)q * room + i] : 0;
    const double* y = raw + (long)col * d;
    double s = 0.0;
    for (int h = lane; h < d; h += 16) {
      const double z = __dmul_rn(__dsub_rn(x[h], y[h]), inverse);
      s = __fma_rn(z, z, s);
    }
    for (int j = 8; j; j >>= 1) s = __dadd_rn(s, __shfl_down_sync(0xffffffffu, s, j, 16));
    if (!lane && i < (int)n) {
      ids[i] = col;
      key[i] = s + (spread ? spread[first + q] + spread[col] : 0.0);
    }
  }
  __syncthreads();
  for (int width = 2; width <= size; width <<= 1) {
    for (int step = width / 2; step; step >>= 1) {
      if (t < size / 2) {
        const int lo = (t & (-step)) + t, hi = lo + step;
        const double a = key[lo], b = key[hi];
        const u32 i = ids[lo], j = ids[hi];
        const bool less = b < a || (a == b && j < i);
        const bool exchange = less != bool(lo & width);
        key[lo] = exchange ? b : a;
        key[hi] = exchange ? a : b;
        ids[lo] = exchange ? j : i;
        ids[hi] = exchange ? i : j;
      }
      __syncthreads();
    }
  }
  for (int j = t; j < k; j += 256) {
    chosen[(long)q * k + j] = ids[j];
    distance[(long)q * k + j] = key[j];
  }
}

namespace neighbours {
struct Sites {
  const double *data, *origin, *spread;
  int2 *digits, *other;
  int* bias;
  double* norm;
  float* error;
  int n, stride, d, blocks;
  double inverse;
};
struct Page {
  int first, count, k, room;
  int *top, *bar;
  u32 *ids, *found;
};
constexpr int missing = -(1 << 30) - (1 << 29);
}  // namespace neighbours

extern "C" __global__ void digits(neighbours::Sites x, u32* failed) {
  const int t = blockIdx.x * 256 + threadIdx.x;
  const int i = t / 4, lane = t % 4;
  double sum = 0.0;
  float err = 0.0f;
  for (int m = 0; m < x.blocks; ++m) {
    int h[8], l[8];
#pragma unroll
    for (int a = 0; a < 8; ++a) {
      const int col = m * 32 + lane * 4 + a % 4 + (a / 4) * 16;
      double z = 0.0;
      if (i < x.n && col < x.d) z = __dmul_rn(__dmul_rn(__dsub_rn(x.data[i * x.d + col], x.origin[col]), x.inverse), 127.0);
      h[a] = __double2int_rn(fmax(-127.0, fmin(127.0, z)));
      l[a] = __double2int_rn(fmax(-128.0, fmin(127.0, 256.0 * (z - (double)h[a]))));
      const double v = (double)h[a] + (double)l[a] / 256.0;
      if (!(fabs(z) <= 128.0)) atomicOr(failed, 1u);
      sum += v * v;
      float e = __double2float_ru(fabs(z - v));
      err = __fadd_ru(err, __fmul_ru(e, e));
    }
    x.digits[2 * m * x.stride * 4 + t] = make_int2(integer::load_packed(h), integer::load_packed(h + 4));
    x.digits[(2 * m + 1) * x.stride * 4 + t] = make_int2(integer::load_packed(l), integer::load_packed(l + 4));
    const int place = (i % (x.stride / 64)) * 64 + i / (x.stride / 64);
    x.other[2 * m * x.stride * 4 + place * 4 + lane] = make_int2(integer::load_packed(h), integer::load_packed(h + 4));
    x.other[(2 * m + 1) * x.stride * 4 + place * 4 + lane] = make_int2(integer::load_packed(l), integer::load_packed(l + 4));
  }
  for (int step = 2; step; step >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, step, 4);
    err = __fadd_ru(err, __shfl_down_sync(0xffffffffu, err, step, 4));
  }
  if (!lane) {
    double spread = (i < x.n && x.spread) ? x.spread[i] : 0.0;
    if (!(spread >= 0.0 && spread <= x.d)) {
      atomicOr(failed, 1u);
      spread = 0.0;
    }
    x.norm[i] = sum;
    x.error[i] = __fsqrt_ru(err);
    atomicMax((u32*)(x.error + x.stride), __float_as_uint(x.error[i]));
    x.bias[(i % (x.stride / 64)) * 64 + i / (x.stride / 64)] = __double2int_rn(128.0 * (sum + 16129.0 * spread));
  }
}

// One warp: 16 queries against one stripe of 64 sites. The first visit
// retains a maximum; on the second it lists all sites above the bound.
template <bool emit>
static __device__ __forceinline__ void stripes(neighbours::Sites x, neighbours::Page y) {
  using namespace neighbours;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int col = 64 * blockIdx.x;
  const int query = 16 * (8 * blockIdx.y + warp);
  if (query >= y.count) return;
  const int source = y.first + query;
  int a[8][4] = {}, b[8][4] = {}, c[8][4] = {};
  for (int tile = 0; tile < x.blocks; ++tile) {
    const int2* base = x.digits + tile * x.stride * 8 + lane;
    const int2* u = base + source * 4;
    int2 h[2] = {u[0], u[32]}, l[2] = {u[4 * x.stride], u[4 * x.stride + 32]};
    const int2* v = x.other + tile * x.stride * 8 + lane + col * 4;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int2 hh = v[j * 32], ll = v[x.stride * 4 + j * 32];
      integer::mul(a[j], h[0], h[1], hh);
      integer::mul(b[j], h[0], h[1], ll);
      integer::mul(b[j], l[0], l[1], hh);
      integer::mul(c[j], l[0], l[1], ll);
    }
  }
  const int p0 = x.bias[col + lane], p1 = x.bias[col + lane + 32];
  int bar[2] = {};
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int i = query + lane / 4 + 8 * k;
    if (emit && i < y.count) bar[k] = y.bar[i];
  }
  int best[2] = {missing, missing};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int l = 0; l < 2; ++l) {
      const int pos = 8 * (j % 4) + 2 * (lane % 4) + l;
      const int bias = __shfl_sync(0xffffffffu, j < 4 ? p0 : p1, pos);
      const int r = blockIdx.x + (32 * (j / 4) + pos) * (x.stride / 64);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int h = 2 * k + l;
        const int i = query + lane / 4 + 8 * k;
        const int v = (r >= x.n || r == i + y.first) ? missing : (a[j][h] * 256 + b[j][h] + (c[j][h] >> 8) - bias);
        if (emit) {
          if (i < y.count && v >= bar[k]) {
            const u32 at = atomicAdd(y.found + i, 1u);
            if (at < (u32)y.room) y.ids[i * y.room + at] = r;
          }
        } else best[k] = max(best[k], v);
      }
    }
  }
  if (!emit) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      int z = best[k];
      z = max(z, __shfl_down_sync(0xffffffffu, z, 2, 4));
      z = max(z, __shfl_down_sync(0xffffffffu, z, 1, 4));
      const int i = query + lane / 4 + 8 * k;
      if (i < y.count && !(lane % 4)) y.top[i * (x.stride / 64) + blockIdx.x] = z;
    }
  }
}
extern "C" __global__ void stripe_best(neighbours::Sites x, neighbours::Page y) { stripes<false>(x, y); }
extern "C" __global__ void stripe_emit(neighbours::Sites x, neighbours::Page y) { stripes<true>(x, y); }

extern "C" __global__ void stripe_kth(neighbours::Sites x, neighbours::Page y) {
  const int q = blockIdx.x, t = threadIdx.x, n = x.stride / 64;
  __shared__ u32 row[1024], hist[256];
  for (int c = t; c < n; c += 256) row[c] = 0x7fffffffu - (u32)y.top[q * n + c];
  __syncthreads();
  const int kth = (int)(0x7fffffffu - smallest(row, n, y.k, hist));
  if (!t) {
    const double eps = enclosure(x.d, x.error[y.first + q], x.error[x.stride]);
    // Score error < 2: the omitted fraction of the dot product and the
    // rounding of the bias. Include query spread in the distance bound
    // even though this term is constant across all references.
    const int delta = 2;
    const int i = y.first + q;
    const double norm = __dadd_ru(x.norm[i], x.spread ? __dmul_ru(127.0 * 127.0, x.spread[i]) : 0.0);
    const double high = __dsub_ru(norm, ((double)kth - delta) / 128.0);
    const double extra = __dmul_ru(512.0 * eps, __dadd_ru(__dsqrt_ru(fmax(high, 0.0)), eps));
    const int move = 2 * delta + __double2int_ru(extra);
    y.bar[q] = max(neighbours::missing + 1, kth - move);
    y.found[q] = 0;
  }
}
#else

// Unsigned keys in ascending order, best score first.
static __device__ __forceinline__ u32 key_of(float score) {
  const u32 b = __float_as_uint(score);
  return b >> 31 ? b : ~b & 0x7fffffffu;
}
static __device__ __forceinline__ float score_of(u32 key) { return __uint_as_float(key >> 31 ? key : ~key & 0x7fffffffu); }

// Lowest score that may still belong to a reference as good as `bar`.
static __device__ __forceinline__ float least(float bar, float margin) { return bar - margin - fabsf(bar) * 2.4e-7f - 1.2e-38f; }

// One thread forms the products of 8 queries with 8 references.
struct Tile {
  float at[8][8];
  __device__ __forceinline__ Tile(const float* query, long queries, const float* ref, long refs, int d) {
#pragma unroll
    for (int q = 0; q < 8; ++q) {
#pragma unroll
      for (int r = 0; r < 8; ++r) at[q][r] = 0.0f;
    }
    for (int h = 0; h < d; ++h, query += queries, ref += refs) {
      const float4 a0 = *reinterpret_cast<const float4*>(query), a1 = *reinterpret_cast<const float4*>(query + 4);
      const float4 b0 = *reinterpret_cast<const float4*>(ref), b1 = *reinterpret_cast<const float4*>(ref + 4);
      const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int q = 0; q < 8; ++q) {
#pragma unroll
        for (int r = 0; r < 8; ++r) at[q][r] = fmaf(a[q], b[r], at[q][r]);
      }
    }
  }
};

// out[q * refs + r] = x_q . y_r. A block of 256 threads: 64 queries, 256 references.
extern "C" __global__ void products(const float* query, long queries, const float* ref, long refs, int d, float* out) {
  const int q0 = blockIdx.y * 64 + threadIdx.x / 32 * 8, r0 = blockIdx.x * 256 + threadIdx.x % 32 * 8;
  const Tile t(query + q0, queries, ref + r0, refs, d);
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    float4* to = reinterpret_cast<float4*>(out + (q0 + q) * refs + r0);
    to[0] = make_float4(t.at[q][0], t.at[q][1], t.at[q][2], t.at[q][3]);
    to[1] = make_float4(t.at[q][4], t.at[q][5], t.at[q][6], t.at[q][7]);
  }
}

// For every query the references that may be among its k nearest. A block of
// 256 threads serves one query. The best of each of 256 * parts disjoint sets of
// references gives a first bar: k of those bests reach it. What reaches the bar is
// listed, and the exact k-th best score of the list gives the final one.
// found[q] is the number listed; above `room` the list is incomplete.
extern "C" __global__ void candidates(const float* score, const float* bias, long refs, int n, const float* margin, int self,
                                      int k, int parts, int room, u32* id, u32* found) {
  extern __shared__ u32 pool[];
  const int q = blockIdx.x, me = threadIdx.x, own = self < 0 ? -1 : self + q;
  u32 *tally = pool, *count = pool + 256, *best = pool + 258, *key = best, *which = best + room;
  score += q * refs;
  for (int p = 0; p < parts; ++p) best[p * 256 + me] = 0xffffffffu;
  for (int r = me, p = 0; r < n; r += 256, p = p + 1 == parts ? 0 : p + 1) {
    if (r == own) continue;
    const u32 v = key_of(score[r] - bias[r]);
    if (v < best[p * 256 + me]) best[p * 256 + me] = v;
  }
  __syncthreads();
  float bar = score_of(smallest(best, 256 * parts, k, tally));
  if (!me) count[0] = count[1] = 0;
  __syncthreads();
  float low = least(bar, margin[q]);
  for (int r = me; r < n; r += 256) {
    const float s = score[r] - bias[r];
    if (!(s >= low) || r == own) continue;
    const u32 at = atomicAdd(&count[0], 1u);
    if (at < (u32)room) {
      key[at] = key_of(s);
      which[at] = r;
    }
  }
  __syncthreads();
  const int listed = count[0];
  if (listed > room) {
    if (!me) found[q] = listed;
    return;
  }
  bar = score_of(smallest(key, listed, k < listed ? k : listed, tally));
  low = least(bar, margin[q]);
  for (int i = me; i < listed; i += 256) {
    if (score_of(key[i]) >= low) id[(long)q * room + atomicAdd(&count[1], 1u)] = which[i];
  }
  __syncthreads();
  if (!me) found[q] = count[1];
}

struct Closest {
  float first, second;  // the two best scores
  u32 id;               // of the best one
  __device__ __forceinline__ void meet(float score, u32 r) {
    if (score > first) {
      second = first;
      first = score;
      id = r;
    } else if (score > second) {
      second = score;
    }
  }
  __device__ __forceinline__ void meet(const Closest& o) {
    if (o.first > first) {
      second = first > o.second ? first : o.second;
      first = o.first;
      id = o.id;
    } else if (o.first > second) {
      second = o.first;
    }
  }
};

// The best reference of 64 queries among 256, one column of `part` per block.
extern "C" __global__ void closest(const float* query, long queries, const float* ref, const float* bias, long refs, int n, int d, Closest* part) {
  __shared__ Closest seen[64][32];
  const int me = threadIdx.x, q0 = me / 32 * 8, r0 = blockIdx.x * 256 + me % 32 * 8, row = blockIdx.y * 64;
  const Tile t(query + row + q0, queries, ref + r0, refs, d);
  float shift[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) shift[r] = r0 + r < n ? bias[r0 + r] : 3.4e38f;
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    Closest c = {-3.4e38f, -3.4e38f, 0u};
#pragma unroll
    for (int r = 0; r < 8; ++r) c.meet(t.at[q][r] - shift[r], r0 + r);
    seen[q0 + q][me % 32] = c;
  }
  __syncthreads();
  if (me >= 64) return;
  Closest c = seen[me][0];
  for (int i = 1; i < 32; ++i) c.meet(seen[me][i]);
  part[(long)(row + me) * (refs / 256) + blockIdx.x] = c;
}

// The nearest reference of every query, or the top bit when a second one is within the margin.
extern "C" __global__ void decide(const Closest* part, int parts, int queries, const float* margin, u32* id) {
  const int q = blockIdx.x * 256 + threadIdx.x;
  if (q >= queries) return;
  Closest c = part[(long)q * parts];
  for (int p = 1; p < parts; ++p) c.meet(part[(long)q * parts + p]);
  id[q] = c.id | (c.second >= least(c.first, margin[q]) ? 0x80000000u : 0u);
}

// Rows grouped by proposal, packed once. An assignment or a merge never
// moves rows on the device: it only concatenates their group ranges.
extern "C" __global__ void pack_rows(const double* rows, long offset, long count, long features, long stride, double* matrix) {
  __shared__ double tile[32][33];
  const int x = threadIdx.x % 32, y = threadIdx.x / 32;
  const long base = 32L * blockIdx.x, start = 32L * blockIdx.y;
  for (int q = y; q < 32; q += 8) {
    if (base + q < count && start + x < features) tile[q][x] = rows[(base + q) * features + start + x];
  }
  __syncthreads();
  for (int q = y; q < 32; q += 8) {
    if (base + x < count && start + q < features) matrix[(start + q) * stride + offset + base + x] = tile[x][q];
  }
}

// Device view of the two physical ranges already arranged by the row
// store. Casting to double and all three arithmetic operations match the
// host's load_normalized exactly, including division rather than a product
// with a rounded reciprocal.
struct RawRows {
  const void *first, *last;
  const u32* index;
  const double* gauge;
  long long split;
  double unit;
  long long bytes;
  __device__ __forceinline__ double get(long i, long h, long d) const {
    const long long p = index[i];
    const void* table = p < split ? first : last;
    const long long j = (p < split ? p : p - split) * d + h;
    const double x = bytes == sizeof(float) ? (double)static_cast<const float*>(table)[j] : static_cast<const double*>(table)[j];
    return __dsub_rn(__ddiv_rn(__dsub_rn(x, gauge[h]), unit), gauge[d + h]);
  }
};

extern "C" __global__ void block_page(RawRows rows, long first, long n, long d, double* out) {
  const long i = 8L * blockIdx.x + threadIdx.x / 32;
  if (i < n) {
    for (long h = threadIdx.x % 32; h < d; h += 32) out[i * d + h] = rows.get(first + i, h, d);
  }
}

// The CPU dot product: eight independent accumulators, a fixed tree, then
// the tail. Subtractions, products and additions are individually rounded.
static __device__ __forceinline__ double line_at(const double* data, long stride, long d, const double* center, const double* axis, RawRows raw, long at) {
  double sums[8] = {};
  long h = 0;
  for (; h + 8 <= d; h += 8) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const double x = __dsub_rn(raw.index ? raw.get(at, h + j, d) : data[(h + j) * stride + at], center[h + j]);
      sums[j] = __dadd_rn(sums[j], __dmul_rn(x, axis[h + j]));
    }
  }
  double s = ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7]));
  for (; h < d; ++h) s = __dadd_rn(s, __dmul_rn(__dsub_rn(raw.index ? raw.get(at, h, d) : data[h * stride + at], center[h]), axis[h]));
  return s;
}

using U64 = unsigned long long;
// The same logarithmic bin index as detail::rung. The bin count is twice
// half. Buffer entries hold unsigned count, two's-complement sum and a
// 128-bit square sum, low word first. Integers commute, including the carry.
static __device__ __forceinline__ int index_of(long long q, int fine, int half) {
  const U64 m = (U64)(q < 0 ? -q : q);
  const int shift = max(0, 63 - fine - __clzll(m | 1ull));
  const int at = (shift << fine) + (int)(m >> shift);
  return q < 0 ? half - at : half + at;
}

// One block per piece of 256 rows in the original order of either side.
// The table of pairs (end, displacement) maps each piece to packed rows.
extern "C" __global__ void project_line(const double* data, long stride, long d, long a, long b, double left, double right, double units,
                                        const double* v, const long* list, int ranges, int fine, int half, long long* fixed, U64* bins,
                                        double* totals, RawRows raw) {
  const int lane = threadIdx.x;
  const long pieces = (a + 255) / 256;
  const bool second = blockIdx.x >= pieces;
  const long first = 256 * ((long)blockIdx.x - (second ? pieces : 0));
  const long size = second ? b : a;
  const long i = first + lane + (second ? a : 0);
  __shared__ double cube[256];
  if (first + lane < size) {
    int lo = 0, hi = ranges;
    while (lo < hi) {
      const int m = lo + (hi - lo) / 2;
      if (i < list[2 * m]) hi = m;
      else lo = m + 1;
    }
    const double u = line_at(data, stride, d, v + (second ? 2 * d : d), v, raw, i + list[2 * lo + 1]);
    cube[lane] = __dmul_rn(__dmul_rn(u, u), u);
    const double y = __dmul_rn(__dadd_rn(u, second ? right : left), units);
    const long long q = __double2ll_rn(fmax(-double(1ULL << 61), fmin(y, double(1ULL << 61))));
    fixed[i] = q;
    U64* cell = bins + 4 * index_of(q, fine, half);
    const U64 t = (U64)(q < 0 ? -q : q), low = t * t, high = __umul64hi(t, t);
    atomicAdd(cell, 1ULL);
    atomicAdd(cell + 1, (U64)q);
    const U64 before = atomicAdd(cell + 2, low);
    atomicAdd(cell + 3, high + (before + low < before));
  }
  __syncthreads();
  if (!lane) {
    double sum = 0.0;
    for (int j = 0; j < 256 && first + j < size; ++j) sum = __dadd_rn(sum, cube[j]);
    totals[blockIdx.x] = sum;
  }
}

extern "C" __global__ void select_line(const long long* fixed, long count, int fine, int half, const unsigned char* open, u32* found, U64* key) {
  const long i = 256L * blockIdx.x + threadIdx.x;
  if (i < count) {
    const long long q = fixed[i];
    if (open[index_of(q, fine, half)]) key[atomicAdd(found, 1u)] = (U64)q ^ (1ull << 63);
  }
}

// Conjugate gradients in the original scaled coordinates. Every reduction
// has a specified order: eight lanes inside a segment, ordered rows at its
// tail, then the segments of each side, and finally the original pieces.
namespace heat {
struct Equation {
  int rows, parts, sections, split;
  const long* ptr;
  const unsigned short* col;
  const double* energy;
  const int4* range;  // lo, hi, graph offset, 2*piece + side
  const int* begin;   // first segment of each piece
  const double* coarse;
  double *root, *inverse, *column, *p, *r, *wide, *x, *s, *sum, *step;
};
// The recurrence state is small enough to keep in one cache line per phase.
enum Field {
  kDone,
  kValue,
  kScale,
  kTolerance,
  kNullLeft,
  kNullRight,
  kHeatLeft,
  kHeatRight,
  kRho,
  kJump,
  kStep,
  kLeakLeft,
  kLeakRight,
  kKeep,
  kDriftLeft,
  kDriftRight,
  kLift
};
static __device__ __forceinline__ double reduce8(const double* lane) {
  return ((lane[0] + lane[4]) + (lane[2] + lane[6])) + ((lane[1] + lane[5]) + (lane[3] + lane[7]));
}
static __device__ __forceinline__ double product(double a, double b) { return __dmul_rn(a, b); }
static __device__ __forceinline__ double total(const double* a, int n) {
  double v = 0.0;
  for (int i = 0; i < n; ++i) v = __dadd_rn(v, a[i]);
  return v;
}
// All terms have already been multiplied with round-to-nearest.
template <int N>
static __device__ __forceinline__ void terms(const Equation& q, int n, double a, double b, double c) {
  const int t = threadIdx.x;
  __shared__ double part[N][256];
  part[0][t] = a;
  part[1][t] = b;
  if (N == 3) part[2][t] = c;
  __syncthreads();
  double z = 0.0;
  const int col = t / 8, lane = t % 8;
  const int end = n / 8 * 8;
  if (col < N) {
    for (int j = lane; j < end; j += 8) z = __dadd_rn(z, part[col][j]);
  }
  __syncthreads();
  // A tail shorter than eight must remain untouched.
  if (col < N && end) part[col][lane] = z;
  __syncthreads();
  if (t < N) {
    double s = end ? reduce8(part[t]) : 0.0;
    for (int j = end; j < n; ++j) s = __dadd_rn(s, part[t][j]);
    q.sum[t * q.sections + blockIdx.x] = s;
  }
}
struct Wave {
  Equation equation[8];
  double *w, *y;
  const unsigned short* order;
  int n, count, b;
};
}  // namespace heat

extern "C" __global__ void heat_apply(heat::Wave wave) {
  const heat::Equation& q = wave.equation[blockIdx.y];
  if (blockIdx.x >= q.sections) return;
  using namespace heat;
  if (q.step[kDone]) return;
  const int4 a = q.range[blockIdx.x];
  const int i = a.x + threadIdx.x;
  double u = 0.0, v = 0.0, w = 0.0;
  if (i < a.y) {
    const double s = wave.b ? (q.p[i] - product(q.inverse[i], wave.y[wave.b * (i + a.z) + blockIdx.y])) : q.s[i];
    if (wave.b) q.s[i] = s;
    u = product(q.column[i], q.p[i]);
    v = product(q.p[i], s);
    w = product(q.root[i], s);
  }
  terms<3>(q, a.y - a.x, u, v, w);
}

extern "C" __global__ void heat_step(heat::Wave wave) {
  const heat::Equation& q = wave.equation[blockIdx.y];
  if (blockIdx.x >= q.sections) return;
  using namespace heat;
  if (q.step[kDone]) return;
  __shared__ double sums[3 * 512], full[4];
  const int t = threadIdx.x, s = q.sections;
  for (int j = t; j < 3 * s; j += 256) sums[j] = q.sum[j];
  __syncthreads();
  if (t < 4) {
    const int first = t < 3 ? t * s : 2 * s + q.split;
    const int count = t < 2 ? s : (t == 2 ? q.split : s - q.split);
    full[t] = total(sums + first, count);
  }
  __syncthreads();
  double* st = q.step;
  const double along = full[0], curvature = full[1] - product(along, along);
  if (!(curvature > 0.0)) {
    if (!t) st[kDone] = -1.0;
    return;
  }
  if (t < 2) st[kLeakLeft + t] = __ddiv_rn(full[2 + t] - product(along, st[kNullLeft + t]), st[kHeatLeft + t]);
  if (!t) {
    const double step = __ddiv_rn(st[kRho], curvature);
    st[kValue] = __dadd_rn(st[kValue], product(product(st[kScale], step), st[kRho]));
    st[kJump] = along;
    st[kStep] = step;
  }
}

extern "C" __global__ void heat_residual(heat::Wave wave) {
  const heat::Equation& q = wave.equation[blockIdx.y];
  if (blockIdx.x >= q.sections) return;
  using namespace heat;
  const double* st = q.step;
  if (st[kDone]) return;
  const int4 a = q.range[blockIdx.x];
  const int i = a.x + threadIdx.x;
  double u = 0.0, v = 0.0;
  if (i < a.y) {
    q.x[i] = __dadd_rn(q.x[i], product(st[kStep], q.p[i]));
    const double s = q.s[i] - product(q.column[i], st[kJump]) - product(q.root[i], st[kLeakLeft + (a.w & 1)]);
    const double r = q.r[i] - product(st[kStep], s);
    q.r[i] = r;
    u = product(r, r);
    v = product(q.root[i], r);
  }
  terms<2>(q, a.y - a.x, u, v, 0.0);
}

// One correction on the coarse proposal space, in its original order. The
// matrix is packed by column, so a warp reads neighbouring coefficients.
extern "C" __global__ void heat_correct(heat::Wave wave) {
  const heat::Equation& q = wave.equation[blockIdx.y];
  if (blockIdx.x >= q.sections) return;
  using namespace heat;
  double* st = q.step;
  if (st[kDone]) return;
  __shared__ double sum[2 * 512], inner[256], work[256], full[3];
  const int t = threadIdx.x, s = q.sections, m = q.parts;
  for (int j = t; j < 2 * s; j += 256) sum[j] = q.sum[j];
  __syncthreads();
  if (t < 3) {
    const int first = t < 2 ? t * s : s + q.split;
    const int count = t == 0 ? s : (t == 1 ? q.split : s - q.split);
    full[t] = total(sum + first, count);
  }
  if (t < m) inner[t] = total(sum + s + q.begin[t], q.begin[t + 1] - q.begin[t]);
  __syncthreads();
  if (t < m) {
    double acc[8] = {};
    int j = 0;
    for (; j + 8 <= m; j += 8) {
#pragma unroll
      for (int l = 0; l < 8; ++l) acc[l] = __dadd_rn(acc[l], product(q.coarse[(j + l) * m + t], inner[j + l]));
    }
    double y = reduce8(acc);
    for (; j < m; ++j) y = __dadd_rn(y, product(q.coarse[j * m + t], inner[j]));
    st[kLift + t] = y;
    work[t] = product(y, inner[t]);
  }
  __syncthreads();
  if (t < 2) st[kDriftLeft + t] = __ddiv_rn(full[t + 1], st[kHeatLeft + t]);
  if (!t) {
    const double rr = full[0] - __ddiv_rn(product(full[1], full[1]), st[kHeatLeft]) - __ddiv_rn(product(full[2], full[2]), st[kHeatRight]);
    const double energy = rr + total(work, m);
    st[kKeep] = __ddiv_rn(energy, st[kRho]);
    st[kRho] = energy;
    if (!(rr > st[kTolerance])) st[kDone] = 1.0;
  }
}

extern "C" __global__ void heat_advance(heat::Wave wave) {
  const heat::Equation& q = wave.equation[blockIdx.y];
  if (blockIdx.x >= q.sections) return;
  using namespace heat;
  const double* st = q.step;
  if (st[kDone]) return;
  const int4 a = q.range[blockIdx.x];
  const int i = a.x + threadIdx.x;
  if (i < a.y) {
    const double r = q.r[i] - product(q.root[i], st[kDriftLeft + (a.w & 1)]);
    const double p = r + product(q.root[i], st[kLift + (a.w >> 1)]) + product(st[kKeep], q.p[i]);
    q.r[i] = r;
    q.p[i] = p;
    if (wave.b) wave.w[wave.b * (i + a.z) + blockIdx.y] = product(q.inverse[i], p);
    else q.wide[i + a.z] = product(q.inverse[i], p);
  }
}

// A group of eight lanes walks a complete row. Warp shuffles perform the
// same folding tree as the host, followed by any remaining terms in order.
extern "C" __global__ void heat_gather(heat::Wave wave) {
  const heat::Equation& q = wave.equation[blockIdx.y / 8];
  if (blockIdx.x >= q.sections) return;
  using namespace heat;
  if (q.step[kDone]) return;
  const int4 a = q.range[blockIdx.x];
  const int t = a.x + 32 * (blockIdx.y % 8) + threadIdx.x / 8;
  const unsigned mask = __ballot_sync(0xffffffffu, t < a.y);
  if (t >= a.y) return;
  const int lane = threadIdx.x % 8, u = wave.order[t + a.z], i = u - a.z;
  const long begin = q.ptr[u], end = q.ptr[u + 1];
  const int tail = (int)((end - begin) & 7);
  double z = 0.0;
  for (long p = begin + lane; p < end - tail; p += 8) z = __dadd_rn(z, product(q.energy[p], q.wide[q.col[p]]));
  const long h = end - tail + lane;
  const double last = lane < tail ? product(q.energy[h], q.wide[q.col[h]]) : 0.0;
  z += __shfl_down_sync(mask, z, 4, 8);
  z += __shfl_down_sync(mask, z, 2, 8);
  z += __shfl_down_sync(mask, z, 1, 8);
#pragma unroll
  for (int j = 0; j < 7; ++j) {
    const double v = __shfl_sync(mask, last, j, 8);
    if (j < tail) z = __dadd_rn(z, v);
  }
  if (!lane) q.s[i] = q.p[i] - product(q.inverse[i], z);
}

// Scatter contacts by destination span without changing their order within
// a span. Each warp owns eight successive rows in voltage order. The order
// of different span pairs is unimportant; only their internal order counts.
namespace slices {
struct Plan {
  int n, sites, spans, stripes;
  const long* ptr;
  const unsigned short* col;
  const double* area;
  int *rank, *order;
  u32 *offset, *place, *base, *length, *reserve, *segment;
  double *packed, *tail, *head, *out, *table;
};
}  // namespace slices
extern "C" __global__ void invert_rank(slices::Plan s) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i == 0) *s.reserve = 0;
  if (i < s.sites && s.rank[i] >= 0) s.order[s.rank[i]] = i;
}
extern "C" __global__ void number_links(slices::Plan s) {
  const int t = threadIdx.x, w = t / 32, lane = t % 32;
  const int stripe = blockIdx.x * 8 + w, first = stripe * 8;
  const int a = first / 256;
  __shared__ u32 bucket[8][256];
  for (int b = lane; b < s.spans; b += 32) bucket[w][b] = 0;
  __syncwarp();
  for (int i = first; i < first + 8 && i < s.n; ++i) {
    const int site = s.order[i];
    const long end = s.ptr[site + 1];
    for (long p = s.ptr[site]; p < end; p += 32) {
      const int j = p + lane < end ? s.rank[s.col[p + lane]] : -1;
      const int b = j > i ? j / 256 : -1;
      // There are at most 65536/256 spans. Intersect bit ballots
      // to find all lanes with the same destination, also on Pascal.
      unsigned peers = __ballot_sync(0xffffffffu, b >= 0);
#pragma unroll
      for (int bit = 0; bit < 8; ++bit) {
        const bool high = b & (1 << bit);
        const unsigned mask = __ballot_sync(0xffffffffu, high);
        peers &= high ? mask : ~mask;
      }
      const int lead = b >= 0 ? __ffs(peers) - 1 : lane;
      u32 prior = 0;
      if (b >= 0 && lane == lead) {
        prior = bucket[w][b];
        bucket[w][b] = prior + __popc(peers);
      }
      prior = __shfl_sync(0xffffffffu, prior, lead);
      if (b >= 0) s.place[p + lane] = prior + __popc(peers & ((1u << lane) - 1));
      __syncwarp();
    }
  }
  if (stripe < s.stripes)
    for (int b = a + lane; b < s.spans; b += 32) s.offset[stripe * s.spans + b] = bucket[w][b];
}
extern "C" __global__ void locate_links(slices::Plan s) {
  const int a = blockIdx.x, b = threadIdx.x;
  if (b >= s.spans || b < a) return;
  const int first = a * 32, last = min(first + 32, s.stripes);
  u32 total = 0;
  for (int stripe = first; stripe < last; ++stripe) total += s.offset[stripe * s.spans + b];
  const u32 pos = total ? atomicAdd(s.reserve, total) : 0;
  s.base[a * s.spans + b] = pos;
  s.length[a * s.spans + b] = total;
  u32 next = pos;
  for (int stripe = first; stripe < last; ++stripe) {
    u32& take = s.offset[stripe * s.spans + b];
    u32 n = take;
    take = next;
    next += n;
  }
}
extern "C" __global__ void transpose_links(slices::Plan s) {
  const int a = blockIdx.x, i = 256 * a + threadIdx.x;
  if (i >= s.n) return;
  const int site = s.order[i], first = a * 256;
  double head = 0.0, tail = 0.0;
  for (long p = s.ptr[site], end = s.ptr[site + 1]; p < end; ++p) {
    const int j = s.rank[s.col[p]];
    if (j < 0) continue;
    const double c = s.area[p];
    if (j < first) head = __dadd_rn(head, c);
    if (j <= i) continue;
    const int b = j / 256;
    const u32 at = s.offset[(i / 8) * s.spans + b] + s.place[p];
    s.packed[at] = c;
    if (b == a) s.segment[at] = (i % 256) * 256 + (j % 256);
    else tail = __dadd_rn(tail, c);
  }
  s.head[i] = head;
  s.tail[i] = tail;
}
extern "C" __global__ void outer_area(slices::Plan s) {
  const int a = blockIdx.x, b = threadIdx.x;
  if (b >= s.spans) return;
  const int where = a * s.spans + b;
  double acc = 0.0;
  if (b > a) {
    const u32 first = s.base[where], last = first + s.length[where];
    for (u32 p = first; p < last; ++p) acc = __dadd_rn(acc, s.packed[p]);
  }
  s.table[where] = acc;
}
extern "C" __global__ void inner_area(slices::Plan s) {
  const int a = blockIdx.x, t = threadIdx.x, lo = a * 256, i = lo + t;
  const int n = min(s.n - lo, 256);
  __shared__ double tail[256], head[256];
  if (t < n) {
    head[t] = s.head[i];
    tail[t] = s.tail[i];
  }
  __syncthreads();
  if (!t) {
    double v = 0.0;
    for (int p = 0; p < n; ++p) {
      v = __dadd_rn(v, tail[p]);
      tail[p] = v;
    }
  }
  if (t == 32) {
    double v = 0.0;
    for (int p = n; p-- > 0;) {
      const double c = head[p];
      head[p] = v;
      v = __dadd_rn(v, c);
    }
  }
  const int diag = a * s.spans + a;
  const u32 first = s.base[diag], last = first + s.length[diag];
  double inner = 0;
  for (u32 p = first; p < last; ++p) {
    const u32 seg = s.segment[p];
    if ((seg >> 8) > t) break;
    if ((seg & 255) > t) inner = __dadd_rn(inner, s.packed[p]);
  }
  __syncthreads();
  if (t < n) s.out[i] = __dadd_rn(__dadd_rn(inner, tail[t]), head[t]);
}

namespace meet {
using index = unsigned short;
struct Job {
  int n, d;
  double inverse;
  const long long *base, *count;
  const double* raw;
  index* col;
  double* val;
  int *back, *write;
  index* from;
  long long* start;
  index* ids;
  double* weight;
  double* squared;
  u32* invalid;
};
static __device__ __forceinline__ int locate(const index* col, int first, int end, int target) {
  int stop = end;
  while (first < end) {
    int b = (first + end) / 2;
    if (col[b] < target) first = b + 1;
    else end = b;
  }
  return first < stop && col[first] == target ? first : -1;
}
}  // namespace meet

// One block per directed list; sort the membership ids, carrying the
// scalar kernel values unchanged. Count entries in the reverse lists.
extern "C" __global__ void meet_sort(meet::Job x) {
  int i = blockIdx.x, t = threadIdx.x;
  int first = (int)x.base[i], n = (int)(x.base[i + 1] - first);
  __shared__ u32 keys[256];
  __shared__ double values[256];
  if (t < n) {
    const int j = x.col[first + t];
    keys[t] = (j << 8) + t;
    values[t] = x.val[first + t];
    atomicAdd(x.back + j + 1, 1);
  } else keys[t] = 0xffffffffu;
  __syncthreads();
  for (int width = 2; width < 2 * n; width *= 2) {
    for (int step = width >> 1; step; step >>= 1) {
      const int p = t + (t & (-step)), q = p + step;
      if (p < 256) {
        const u32 a = keys[p], b = keys[q];
        const bool swap = (b < a) != bool(p & width);
        keys[p] = swap ? b : a;
        keys[q] = swap ? a : b;
      }
      __syncthreads();
    }
  }
  if (t < n) {
    const u32 key = keys[t];
    x.col[first + t] = key >> 8;
    x.val[first + t] = values[key & 255];
  }
}
// A single ordered integer prefix, over at most 65536 rows.
extern "C" __global__ void meet_offset(meet::Job x, int which) {
  if (threadIdx.x) return;
  int s = 0;
  for (int i = 0; i <= x.n; ++i) {
    if (which) {
      s += (int)x.start[i];
      x.start[i] = s;
    } else {
      s += x.back[i];
      x.back[i] = x.write[i] = s;
    }
  }
}
extern "C" __global__ void meet_back(meet::Job x) {
  int i = blockIdx.x, t = threadIdx.x, at = (int)x.base[i] + t;
  if (at < x.base[i + 1]) {
    int j = x.col[at];
    x.from[atomicAdd(x.write + j, 1)] = i;
  }
}
// Ascending union independent of arrival order. The entire index domain
// fits into a bit per site in the local memory of one workgroup.
extern "C" __global__ void meet_row(meet::Job x, int emit) {
  __shared__ u32 bits[2048];
  __shared__ int scan[8];
  int i = blockIdx.x, t = threadIdx.x;
  for (int j = t; j < 2048; j += 256) bits[j] = 0;
  __syncthreads();
  int k = (int)x.base[i] + t;
  if (k < x.base[i + 1]) {
    int j = x.col[k];
    atomicOr(bits + j / 32, 1u << (j % 32));
  }
  for (k = x.back[i] + t; k < x.back[i + 1]; k += 256) {
    int j = x.from[k];
    atomicOr(bits + j / 32, 1u << (j % 32));
  }
  __syncthreads();
  int have = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) have += __popc(bits[8 * t + j]);
  const int in = have;
  for (int j = 1; j <= 16; j *= 2) {
    int v = __shfl_up_sync(0xffffffffu, have, j);
    if (t % 32 >= j) have += v;
  }
  if (t % 32 == 31) scan[t / 32] = have;
  __syncthreads();
  for (int j = 0; j < t / 32; ++j) have += scan[j];
  if (!emit) {
    if (t == 255) x.start[i + 1] = have;
    return;
  }
  int first = (int)x.start[i] + have - in;
  for (int j = 0; j < 8; ++j) {
    u32 word = bits[8 * t + j];
    while (word) {
      x.ids[first++] = (8 * t + j) * 32 + __ffs(word) - 1;
      word &= word - 1;
    }
  }
}

// One row of the directed contact matrix plus its diagonal. Probe this
// row in increasing order of the other endpoint's directed contacts.
extern "C" __global__ void meet_pairs(meet::Job x) {
  using namespace meet;
  const int i = blockIdx.x, t = threadIdx.x;
  __shared__ int key[512];
  __shared__ double value[512];
  key[t] = key[t + 256] = -1;
  __syncthreads();
  const int pos = (int)x.base[i] + t;
  if (pos < x.base[i + 1]) {
    int j = x.col[pos], slot = (j * 40503u) & 511;
    while (atomicCAS(key + slot, -1, j) != -1) slot = (slot + 1) & 511;
    value[slot] = x.val[pos];
  }
  __syncthreads();
  for (int p = (int)x.start[i] + t; p < x.start[i + 1]; p += 256) {
    const int j = x.ids[p];
    if (j <= i) continue;
    int slot = (j * 40503u) & 511;
    while (key[slot] != -1 && key[slot] != j) slot = (slot + 1) & 511;
    double sum = key[slot] == j ? value[slot] : 0.0;
    for (int q = (int)x.base[j]; q < x.base[j + 1]; ++q) {
      const int h = x.col[q];
      slot = (h * 40503u) & 511;
      while (key[slot] != -1 && key[slot] != h) slot = (slot + 1) & 511;
      const double other = h == i ? 1.0 : (key[slot] == h ? value[slot] : 0.0);
      sum = __dadd_rn(sum, __dmul_rn(x.val[q], other));
    }
    const int at = locate(x.ids, (int)x.start[j], (int)x.start[j + 1], i);
    if (at < 0 || !(sum > 0)) {
      atomicOr(x.invalid, 1u);
      continue;
    }
    x.weight[p] = x.weight[at] = sum;
  }
}
extern "C" __global__ void meet_distance(meet::Job x) {
  const int t = threadIdx.x, lane = t & 15;
  for (int i = blockIdx.x; i < x.n; i += gridDim.x) {
    const double* a = x.raw + i * x.d;
    const int lo = (int)x.start[i], hi = (int)x.start[i + 1];
    for (int j = lo; j < hi; j += 16) {
      const int p = j + t / 16;
      const double* b = x.raw + (p < hi ? x.ids[p] : 0) * x.d;
      double s = 0.0;
      for (int h = lane; h < x.d; h += 16) {
        const double y = __dmul_rn(__dsub_rn(a[h], b[h]), x.inverse);
        s = __fma_rn(y, y, s);
      }
      for (int k = 8; k; k >>= 1) s = __dadd_rn(s, __shfl_down_sync(0xffffffffu, s, k, 16));
      if (!lane && p < hi) x.squared[p] = s;
    }
  }
}

// Fixed-order spectral restart. Work on one induced graph; the two
// reorthogonalisations and the small projected problem retain their order.
namespace mode {
struct Task {
  int n, stride, blocks, basis;
  const long* ptr;
  const unsigned short* col;
  const double *w, *diag, *root, *bend, *inverse;
  double *v, *wide, *a, *b, *st, *h, *mix;
};
enum { kDone, kScale, kBeta, kSquared };
static __device__ __forceinline__ double total(const Task& x, const double* p, int k) {
  double z = 0.0;
  for (int r = 0; r < x.blocks; ++r) z = __dadd_rn(z, p[k * x.blocks + r]);
  return z;
}
static __device__ __forceinline__ double dot(const double* a, const double* b, int n) {
  const int lane = threadIdx.x % 8, tail = n % 8;
  double s = 0.0;
  for (int i = lane; i < n - tail; i += 8) s = __dadd_rn(s, __dmul_rn(a[i], b[i]));
  s += __shfl_down_sync(0xffffffffu, s, 4, 8);
  s += __shfl_down_sync(0xffffffffu, s, 2, 8);
  s += __shfl_down_sync(0xffffffffu, s, 1, 8);
  if (!lane)
    for (int i = n - tail; i < n; ++i) s = __dadd_rn(s, __dmul_rn(a[i], b[i]));
  return s;
}
// Every group of eight lanes handles one column. The complete warp
// participates in the folding tree, including any unused columns.
static __device__ __forceinline__ void many(const Task& x, double* out, int j, double* v, double* w, int count) {
  int q = threadIdx.x / 8;
  const double* other = q <= j ? v + q * x.stride : w;
  const double d = dot(other, w, count);
  if (q <= j + 1 && threadIdx.x % 8 == 0) out[q * x.blocks + blockIdx.x] = d;
}
}  // namespace mode
extern "C" __global__ void mode_scale(mode::Task x, int j) {
  using namespace mode;
  if (x.st[kDone]) return;
  const int lo = 256 * blockIdx.x, t = threadIdx.x, i = lo + t;
  __shared__ double part[256];
  if (i < x.n) {
    const double v = __dmul_rn(x.st[kScale], x.v[j * x.stride + i]);
    part[t] = v;
    x.v[j * x.stride + i] = v;
    x.wide[i] = __dmul_rn(x.inverse[i], v);
  }
  __syncthreads();
  if (t < 32) {
    int side = t / 8;
    const double* other = side == 0 ? x.root : x.bend;
    const double y = dot(other + lo, part, min(256, x.n - lo));
    if (t == 0 || t == 8) x.a[side * x.blocks + blockIdx.x] = y;
  }
}
extern "C" __global__ void mode_times(mode::Task x, int j) {
  using namespace mode;
  if (x.st[kDone]) return;
  const int i = blockIdx.x * 32 + threadIdx.x / 8, lane = threadIdx.x % 8;
  const unsigned mask = __ballot_sync(0xffffffffu, i < x.n);
  if (i >= x.n) return;
  const long first = x.ptr[i], end = x.ptr[i + 1];
  const int tail = (end - first) % 8;
  double z = 0.0;
  for (long p = first + lane; p < end - tail; p += 8) z = __dadd_rn(z, __dmul_rn(x.w[p], x.wide[x.col[p]]));
  const long h = end - tail + lane;
  const double last = lane < tail ? __dmul_rn(x.w[h], x.wide[x.col[h]]) : 0.0;
  z += __shfl_down_sync(mask, z, 4, 8);
  z += __shfl_down_sync(mask, z, 2, 8);
  z += __shfl_down_sync(mask, z, 1, 8);
#pragma unroll
  for (int k = 0; k < 7; ++k) {
    const double c = __shfl_sync(mask, last, k, 8);
    if (k < tail) z = __dadd_rn(z, c);
  }
  if (!lane) x.v[(j + 1) * x.stride + i] = __dsub_rn(__dmul_rn(x.diag[i], x.v[j * x.stride + i]), __dmul_rn(x.inverse[i], z));
}
namespace mode {
template <int correction>
static __device__ __forceinline__ void adjust(Task x, int j) {
  if (x.st[kDone]) return;
  const int lo = 256 * blockIdx.x, t = threadIdx.x, i = lo + t, n = min(256, x.n - lo);
  __shared__ double part[256], c[32];
  double* out = x.v + (j + 1) * x.stride;
  if (!correction) {
    if (t < 2) c[t] = total(x, x.a, t);
  } else if (t <= j + 1) {
    const double d = total(x, correction == 1 ? x.b : x.a, t);
    c[t] = d;
    if (!blockIdx.x) {
      if (t <= j) {
        const int slot = t * x.basis + j;
        x.h[j * x.basis + t] = x.h[slot] = correction == 1 ? d : __dadd_rn(d, x.h[slot]);
      } else if (correction == 2) x.st[kSquared] = d;
    }
  }
  __syncthreads();
  if (i < x.n) {
    double v = out[i];
    if (!correction) v = __dadd_rn(v, __dsub_rn(__dmul_rn(x.root[i], 2.0 * c[0]), __dmul_rn(x.bend[i], c[1])));
    else
      for (int k = 0; k <= j; ++k) v = __dsub_rn(v, __dmul_rn(c[k], x.v[k * x.stride + i]));
    part[t] = v;
    out[i] = v;
  }
  __syncthreads();
  if (correction == 2) {
    if (t < 32) {
      double z = dot(part, part, n);
      if (!t) x.b[blockIdx.x] = z;
    }
  } else many(x, correction == 1 ? x.a : x.b, j, x.v + lo, part, n);
}
}  // namespace mode
extern "C" __global__ void mode_off(mode::Task x, int j) { mode::adjust<0>(x, j); }
extern "C" __global__ void mode_first(mode::Task x, int j) { mode::adjust<1>(x, j); }
extern "C" __global__ void mode_last(mode::Task x, int j) { mode::adjust<2>(x, j); }
extern "C" __global__ void mode_test(mode::Task x, int j) {
  using namespace mode;
  if (threadIdx.x || x.st[kDone]) return;
  const double b = __dsqrt_rn(total(x, x.b, 0));
  x.st[kBeta] = b;
  if (!(b > __dmul_rn(0.717, __dsqrt_rn(x.st[kSquared]))) || j + 1 >= x.n) x.st[kDone] = j + 1;
  else {
    x.st[kScale] = __ddiv_rn(1.0, b);
    if (j + 1 < x.basis) x.h[j * x.basis + j + 1] = x.h[(j + 1) * x.basis + j] = b;
  }
}
extern "C" __global__ void mode_mix(mode::Task x, int size, int kept) {
  const int i = 256 * blockIdx.x + threadIdx.x;
  if (i >= x.n) return;
  double sum[10] = {};
  for (int j = 0; j < size; ++j) {
    const double z = x.v[j * x.stride + i];
#pragma unroll
    for (int k = 0; k < 10; ++k)
      if (k < kept) sum[k] = __dadd_rn(sum[k], __dmul_rn(x.mix[k * size + j], z));
  }
  if (kept == 1) {
    x.wide[i] = __dmul_rn(sum[0], x.inverse[i]);
    return;
  }
#pragma unroll
  for (int k = 0; k < 10; ++k)
    if (k < kept) x.v[k * x.stride + i] = sum[k];
  x.v[kept * x.stride + i] = x.v[x.basis * x.stride + i];
}

namespace ensemble {
// Each site begins on a sector boundary. Independent systems are interleaved.
// Each lane here carries all eight partial sums. No warp exchange, but more
// columns are live at once. The tail is still serialized.
template <int B>
__device__ void direct(heat::Wave x) {
  const int h = threadIdx.x % B, t0 = (blockIdx.x * blockDim.x + threadIdx.x) / B;
  if (t0 >= x.n) return;
  const int u = x.order[t0];
  const auto& a = x.equation[0];
  const long end = a.ptr[u + 1];
  double part[8] = {};
  long j = a.ptr[u];
  for (; j + 8 <= end; j += 8) {
#pragma unroll
    for (int lane = 0; lane < 8; ++lane) {
      const int index = B * a.col[j + lane] + h;
      part[lane] = __dadd_rn(part[lane], __dmul_rn(a.energy[j + lane], x.w[index]));
    }
  }
  double t = heat::reduce8(part);
  for (; j < end; ++j) t = __dadd_rn(t, __dmul_rn(a.energy[j], x.w[B * a.col[j] + h]));
  x.y[B * u + h] = t;
}
}  // namespace ensemble
extern "C" __global__ void heat_repack(heat::Wave x) {
  const int s = threadIdx.x % x.b, u = (blockIdx.x * 256 + threadIdx.x) / x.b;
  if (u < x.n) x.w[x.b * u + s] = (s < x.count ? x.equation[s].wide[u] : 0.0);
}
extern "C" __global__ void heat_product(heat::Wave x) {
  if (x.b == 4) ensemble::direct<4>(x);
  else ensemble::direct<8>(x);
}

// A signed prefix estimates every level area. Used only to identify terms
// requiring the ordered sum: none of these values enters a model field.
extern "C" __global__ void flux(slices::Plan s) {
  const int u = 8 * blockIdx.x + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (u >= s.sites) return;
  const int i = s.rank[u];
  if (i < 0) return;
  double net = 0.0;
  for (long p = s.ptr[u] + lane, end = s.ptr[u + 1]; p < end; p += 32) {
    const int j = s.rank[s.col[p]];
    if (j >= 0 && j != i) net = __dadd_rn(net, j > i ? s.area[p] : -s.area[p]);
  }
  for (int step = 16; step; step >>= 1) net = __dadd_rn(net, __shfl_down_sync(0xffffffffu, net, step));
  if (!lane) s.out[i] = net;
}

// A possible minimizer needs the contacts wholly straddling its span.
// Sort (rank of source row, original edge index) on return. A full page
// always asks for the complete positive-sum calculation instead.
extern "C" __global__ void across(slices::Plan s, int cut, u32 room) {
  const int u = 8 * blockIdx.x + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (u >= s.sites) return;
  const int i = s.rank[u];
  if (i < 0 || i >= cut) return;
  auto* keys = (unsigned long long*)s.out;
  const long end = s.ptr[u + 1];
  for (long p = s.ptr[u]; p < end; p += 32) {
    const bool need = p + lane < end && s.rank[s.col[p + lane]] >= cut + 256;
    const unsigned mask = __ballot_sync(0xffffffffu, need);
    if (mask) {
      u32 base = !lane ? atomicAdd(s.reserve, __popc(mask)) : 0;
      base = __shfl_sync(0xffffffffu, base, 0);
      const u32 at = base + __popc(mask & ((1u << lane) - 1));
      if (need && at < room) keys[at] = ((unsigned long long)i << 32) + (u32)(p + lane);
    }
  }
}

// A proposal is a contiguous interval of the raw row index. Only the
// independent output cells and pieces run in parallel; within each piece
// the arithmetic tree is that of block_moments on the processor.
namespace moments {
struct Range {
  long begin, end, first, pieces, matrix;
};
struct Piece {
  long begin, end, block;
};
struct Tables {
  const Range* ranges;
  const Piece* pieces;
  double *part, *out, *scatter;
};
}  // namespace moments

extern "C" __global__ void piece_mean(RawRows x, moments::Tables a, long d) {
  const int h = threadIdx.x;
  const long c = blockIdx.x;
  if (h >= d) return;
  const auto p = a.pieces[c];
  double s = 0.0;
  for (long i = p.begin; i < p.end; ++i) s = __dadd_rn(s, x.get(i, h, d));
  a.part[c * (2 * d + 1) + h] = s;
}

extern "C" __global__ void block_mean(moments::Tables a, long d) {
  const int h = threadIdx.x;
  const long b = blockIdx.x;
  if (h >= d) return;
  const auto r = a.ranges[b];
  double sum = 0.0;
  for (long p = r.first; p < r.first + r.pieces; ++p) sum = __dadd_rn(sum, a.part[p * (2 * d + 1) + h]);
  a.out[b * (2 * d + 1) + h] = __ddiv_rn(sum, (double)(r.end - r.begin));
}

extern "C" __global__ void piece_moments(RawRows x, moments::Tables a, long d) {
  extern __shared__ double tile[];
  __shared__ double radius[32];
  const int h = threadIdx.x, lane = h % 32, warp = h / 32;
  const long c = blockIdx.x;
  const auto p = a.pieces[c];
  const int width = (int)d | 1;
  double* out = a.part + c * (2 * d + 1);
  const double* mean = a.out + p.block * (2 * d + 1);
  double s = 0.0, third = 0.0, total = 0.0;
  for (long i = p.begin; i < p.end; i += 32) {
    const int count = (int)(p.end - i < 32 ? p.end - i : 32);
    for (int t = warp; t < count; t += 8) {
      for (int j = lane; j < d; j += 32) tile[t * width + j] = __dsub_rn(x.get(i + t, j, d), mean[j]);
    }
    __syncthreads();
    // All lanes participate in the eight-way shuffle, including the
    // unneeded lanes of the last tile. Their answers are never used.
    const int t = h / 8;
    const double* row = tile + (t < count ? t : 0) * width;
    const double r = mode::dot(row, row, (int)d);
    if (h % 8 == 0) radius[t] = r;
    __syncthreads();
    if (h < d) {
      for (int j = 0; j < count; ++j) {
        const double z = tile[j * width + h];
        s = __dadd_rn(s, z);
        third = __dadd_rn(third, __dmul_rn(radius[j], z));
        if (!h) total = __dadd_rn(total, radius[j]);
      }
    }
    __syncthreads();
  }
  if (h < d) {
    out[h] = s;
    out[d + h] = third;
  }
  if (!h) out[2 * d] = total;
}

extern "C" __global__ void block_moments(moments::Tables a, long d) {
  const int h = threadIdx.x;
  const long b = blockIdx.x, stride = 2 * d + 1;
  if (h >= d) return;
  const auto r = a.ranges[b];
  double trace = 0.0;
  for (long j = 0; j < r.pieces; ++j) trace = __dadd_rn(trace, a.part[(r.first + j) * stride + 2 * d]);
  const double typical = __ddiv_rn(trace, (double)(r.end - r.begin));
  double radial = 0.0;
  for (long j = 0; j < r.pieces; ++j) {
    const double* p = a.part + (r.first + j) * stride + h;
    radial = __dadd_rn(radial, __dsub_rn(p[d], __dmul_rn(typical, p[0])));
  }
  a.out[b * stride + d + h] = radial;
  if (!h) a.out[b * stride + 2 * d] = trace;
}

// Each entry of the upper triangle owns its complete ordered FMA chain,
// irrespective of the number of pieces used for the lower moments.
extern "C" __global__ void block_scatter(RawRows x, moments::Tables a, long d) {
  __shared__ double tile[16][32];
  const int side = ((int)d + 15) / 16;
  const int y = blockIdx.x % side, z = blockIdx.x / side % side;
  const long b = blockIdx.x / (side * side);
  const auto r = a.ranges[b];
  if (r.matrix < 0 || z > y) return;
  const int i = threadIdx.x / 16, j = threadIdx.x % 16;
  const int u = 16 * z + i, v = 16 * y + j;
  const int lane = threadIdx.x % 32, w = (lane < 16 ? z : y) * 16 + j;
  const double* mean = a.out + b * (2 * d + 1);
  double s = 0.0;
  for (long t = r.begin; t < r.end; t += 16) {
    const int count = (int)(r.end - t < 16 ? r.end - t : 16);
    for (int q = threadIdx.x / 32; q < count; q += 8) {
      tile[q][lane] = w < d ? __dsub_rn(x.get(t + q, w, d), mean[w]) : 0.0;
    }
    __syncthreads();
    for (int q = 0; q < count; ++q) s = __fma_rn(tile[q][i], tile[q][16 + j], s);
    __syncthreads();
  }
  if (u <= v && v < d) {
    double* matrix = a.scatter + r.matrix * d * d;
    matrix[u * d + v] = s;
    if (u != v) matrix[v * d + u] = s;
  }
}

// Each warp projects onto one direction. Row dots use one FMA per
// coordinate. Squares are added afterwards in the original order.
extern "C" __global__ void piece_forms(RawRows x, long d, const double* mean, long q, const u32* index, long rows, long chunk, double* out) {
  extern __shared__ double tile[];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const long e = 8L * blockIdx.y + warp;
  const long start = (long)blockIdx.x * chunk;
  const long end = start + chunk < rows ? start + chunk : rows;
  double sum = 0.0;
  for (long i = start; i < end; i += 32) {
    const int count = (int)(end - i < 32 ? end - i : 32);
    for (int t = warp; t < count; t += 8) {
      const long row = index[i + t];
      for (int h = lane; h < d; h += 32) tile[h * 33 + t] = __dsub_rn(x.get(row, h, d), mean[h]);
    }
    __syncthreads();
    if (e < q) {
      const double* v = mean + (e + 1) * d;
      double f = 0.0;
      if (lane < count) {
        for (int h = 0; h < d; ++h) f = __fma_rn(tile[h * 33 + lane], v[h], f);
      }
      const double y = __dmul_rn(f, f);
      for (int t = 0; t < count; ++t) sum = __dadd_rn(sum, __shfl_sync(0xffffffffu, y, t));
    }
    __syncthreads();
  }
  if (lane == 0 && e < q) out[(long)blockIdx.x * q + e] = sum;
}


#endif
