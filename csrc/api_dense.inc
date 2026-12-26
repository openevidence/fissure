
// --------------------------------------------------------------------- dense
extern "C" int fissure_product(const double* x, i64 m, i64 d, const double* w, i64 p, double* out, int threads) {
  return guard([&] { product(x, m, d, w, p, out, threads); });
}
extern "C" int fissure_eigen(const double* a, i64 m, double* value, double* vectors, int threads) {
  return guard([&] {
    Buffer<double> copy(m * m);
    std::copy_n(a, m * m, copy.data());
    symmetric_eigen(copy.data(), m, value, vectors, threads);
  });
}
extern "C" i64 fissure_svd(const double* t, i64 m, i64 n, double* u, double* s, double* v, int threads) {
  i64 rank = -1;
  guard([&] { rank = thin_svd(t, m, n, u, s, v, threads); });
  return rank;
}

// x' S x for a symmetric matrix.
extern "C" int fissure_form(const double* s, i64 d, const double* x, double* out, int threads) {
  return guard([&] {
    *out = parallel_sum(d, std::max<i64>(1, (i64{1} << 16) / d), threads, [&](i64 a, i64 b) {
      double sum = 0.0;
      for (i64 i = a; i < b; ++i) sum += x[i] * dot(s + i * d, x, d);
      return sum;
    });
  });
}
extern "C" int fissure_inner(const double* a, const double* b, i64 n, double* out, int threads) {
  return guard([&] { *out = parallel_sum(n, i64{1} << 16, threads, [&](i64 lo, i64 hi) { return dot(a + lo, b + lo, hi - lo); }); });
}
// out = a + b + w c c' for d x d matrices.
extern "C" int fissure_join(const double* a, const double* b, double w, const double* c, i64 d, double* out, int threads) {
  return guard([&] {
    parallel_for(d, std::max<i64>(1, (i64{1} << 16) / d), threads, [&](i64 lo, i64 hi, int) {
      for (i64 i = lo; i < hi; ++i) {
        const double f = w * c[i];
        for (i64 j = 0; j < d; ++j) out[i * d + j] = a[i * d + j] + b[i * d + j] + f * c[j];
      }
    });
  });
}
