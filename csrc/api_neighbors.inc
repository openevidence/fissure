
// ---------------------------------------------------------------- neighbours
// The k nearest references of every query. Both sources share a location and a
// unit; one table searched against itself leaves every row out of its own list.
extern "C" int fissure_nearest(const Source* ref, const Source* query, const double* spread, i64 k, i32* idx, double* d2, int threads) {
  return guard([&] {
    Ranking want;
    want.k = k;
    want.ref_spread = spread;
    if (ref == query) want.query_spread = spread;
    nearest(*ref, *query, &want, 1, threads, [&](int, i64 i, const u32* id, const double* dist, i64 found) {
      for (i64 c = 0; c < found; ++c) {
        idx[i * k + c] = static_cast<i32>(id[c]);
        d2[i * k + c] = dist[c];
      }
    });
  });
}

// Fractional boundary-shell Shepard voting for query rows with a cutoff tie.
extern "C" int fissure_vote_tied(const Source* ref, const Source* query, const double* rho, const double* width, const double* dk,
                                 const double* tol, const double* tol0, i64 k, const double* rho_ref, const double* tau2_ref,
                                 const double* counts_ref, const i32* target, i64 n_classes, double* probs_out, double* novelty_out,
                                 int threads) {
  return guard([&] {
    const i64 nq = query->n;
    if (nq <= 0) return;
    Buffer<double> reach(nq);
    for (i64 r = 0; r < nq; ++r) reach[r] = dk[r] + tol[r];
    Within(*ref, *query, Ranking{}, reach.data(), nullptr, threads).run(
        [&](i64 r, const std::vector<u32>& ids, const std::vector<double>& d2) {
          const double dk_r = dk[r];
          const double lo = dk_r - tol[r], hi = dk_r + tol[r];
          i64 ic = 0, bc = 0;
          for (std::size_t t = 0; t < ids.size(); ++t) {
            if (d2[t] < lo) {
              ++ic;
            } else if (d2[t] <= hi) {
              ++bc;
            }
          }
          const double rem = static_cast<double>(std::max<i64>(0, k - ic));
          const double pb = (bc > 0 && rem > 0.0) ? rem / static_cast<double>(bc) : 0.0;
          const double rho_r = rho[r];
          const double rho2_r = rho_r * rho_r;
          const double w_r = width[r];
          const double tol0_r = tol0[r];
          double s_max = -std::numeric_limits<double>::infinity();
          for (std::size_t t = 0; t < ids.size(); ++t) {
            if (!(d2[t] <= hi)) continue;
            const bool in = d2[t] < lo;
            const double prob_e = in ? 1.0 : pb;
            if (!(prob_e > 0.0)) continue;
            const u32 j = ids[t];
            const double d2_v = in ? d2[t] : dk_r;
            double ex_e = d2_v - rho2_r;
            if (ex_e <= tol0_r) ex_e = 0.0;
            const double fl2 = rho_ref[j] * rho_ref[j];
            const double local_e = ex_e / w_r;
            const double ref_e = std::max(0.0, d2_v - fl2) / tau2_ref[j];
            const double score_e = std::log(counts_ref[j]) - 0.5 * (local_e + ref_e);
            if (score_e > s_max) s_max = score_e;
          }
          if (!std::isfinite(s_max)) s_max = 0.0;
          std::vector<double> acc(static_cast<std::size_t>(n_classes), 0.0);
          double w_sum = 0.0, num = 0.0, den = 0.0;
          for (std::size_t t = 0; t < ids.size(); ++t) {
            if (!(d2[t] <= hi)) continue;
            const bool in = d2[t] < lo;
            const double prob_e = in ? 1.0 : pb;
            const u32 j = ids[t];
            const double d2_v = in ? d2[t] : dk_r;
            const double fl2 = rho_ref[j] * rho_ref[j];
            num += prob_e * d2_v;
            den += prob_e * (fl2 + tau2_ref[j]);
            if (!(prob_e > 0.0)) continue;
            double ex_e = d2_v - rho2_r;
            if (ex_e <= tol0_r) ex_e = 0.0;
            const double local_e = ex_e / w_r;
            const double ref_e = std::max(0.0, d2_v - fl2) / tau2_ref[j];
            const double score_e = std::log(counts_ref[j]) - 0.5 * (local_e + ref_e);
            const double d_e = std::sqrt(std::max(d2_v, 0.0));
            const double ratio = d_e > 0.0 ? rho_r / d_e : 1.0;
            const double wt = prob_e * std::exp(score_e - s_max) * (ratio * ratio);
            acc[static_cast<std::size_t>(target[j])] += wt;
            w_sum += wt;
          }
          if (w_sum > 0.0) {
            double* out = probs_out + r * n_classes;
            for (i64 c = 0; c < n_classes; ++c) out[c] = acc[static_cast<std::size_t>(c)] / w_sum;
          }
          if (den > 0.0) novelty_out[r] = std::sqrt(num / den);
        });
  });
}
// Whether the machine has a CUDA driver, and whether a device can be used; the
// second call opens it.
extern "C" int fissure_driver() { return detail::Driver().open(); }
extern "C" int fissure_gpu() { return Gpu::get() != nullptr; }
extern "C" void fissure_gpu_always(int always) {
  gpu_price = always ? 0.0 : 1e11;
  gpu_trip = always ? 0.0 : 1e10;
}
extern "C" void fissure_gpu_tally(i64* out) {
  for (int i = 0; i < 4; ++i) out[i] = gpu_tally[i].exchange(0);
}
