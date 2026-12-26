
// ----------------------------------------------------------------- proposals
extern "C" int fissure_propose(i64 n, const i64* ptr, const u16* col, const double* w, const i64* state, i32* labels, int threads) {
  return guard([&] {
    const Labels z = propose(Csr{n, ptr, col, w}, state, threads);
    std::copy(z.begin(), z.end(), labels);
  });
}

extern "C" i64 fissure_contract(i64 n, const i64* ptr, const u16* col, const double* w, const i32* labels, i32 k, i64 room,
                                i64* out_ptr, i32* out_col, double* out_w, int threads) {
  i64 count = -1;
  guard([&] {
    Workshop shop(n, threads);
    const OwnedCsr q = contract(Csr{n, ptr, col, w}, Labels(labels, labels + n), shop);
    count = q.ptr[k];
    if (count > room) return;
    std::copy_n(q.ptr.data(), k + 1, out_ptr);
    std::copy_n(q.w.data(), count, out_w);
    for (i64 p = 0; p < count; ++p) out_col[p] = q.col[p];
  });
  return count;
}

extern "C" int fissure_device_propose(i64 n, const i64* ptr, const u16* col, const double* w, const i64* state, i32* labels, int threads) {
  return guard([&] {
    const Labels z = propose(Csr{n, ptr, col, w}, state, threads, true);
    std::copy(z.begin(), z.end(), labels);
  });
}

extern "C" int fissure_refine(i64 n, const i64* ptr, const u16* col, const double* w, const i32* pilot, i32* labels, int threads) {
  return guard([&] {
    const Labels z = refine(Csr{n, ptr, col, w}, pilot, threads);
    std::copy(z.begin(), z.end(), labels);
  });
}

extern "C" int fissure_device_refine(i64 n, const i64* ptr, const u16* col, const double* w, const i32* pilot, i32* labels, int threads) {
  return guard([&] {
    const Labels z = refine(Csr{n, ptr, col, w}, pilot, threads, true);
    std::copy(z.begin(), z.end(), labels);
  });
}
