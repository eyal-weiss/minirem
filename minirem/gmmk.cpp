// gmmk.cpp -- the soft E-step of a diagonal Gaussian mixture, shared by every arm (exact EM,
// the streaming method, online / incremental EM). Called from gmm.py through ctypes.
//
// Build:  g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC gmmk.cpp -o libgmmk.so
//
// For rows x_i and components k it computes L_ik = [x_i^2, x_i] . W_k + c_k (one dgemm per chunk of
// rows), the row log-likelihoods, the responsibilities, and their statistics
//   n_k = sum_i r_ik,   SQ_k = sum_i r_ik [x_i^2, x_i].
// Responsibilities below exp(-cut) of the row's largest are treated as exactly zero (cut = 50 gives
// 2e-22, under the rounding of the sums). When few entries per row survive, the statistics are
// accumulated entry by entry instead of with a second dgemm.
//
// Rows are split into at most nslots contiguous slots, each accumulated sequentially, and the slots
// are added in order. The result therefore does not depend on the number of threads.
//
// With wdir != NULL it also accumulates the statistics of the net-gain revival rule (see
// NetGain in gmm.py) from each row's top component, in the same row loop.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <omp.h>

extern "C" {

typedef void (*dgemm_t)(char*, char*, int*, int*, int*, double*, double*, int*, double*, int*, double*,
                        double*, int*);
static dgemm_t g_dgemm = nullptr;
void gmmk_set_dgemm(void* p) { g_dgemm = (dgemm_t)p; }
int gmmk_version() { return 4; }

static std::vector<double> g_buf;   // slot accumulators, kept between calls (one caller at a time)

int gmmk_estep(const float* X, const int64_t* idx, int64_t lo, int64_t hi, int d, int K,
               const double* W, const double* c, int chunk, int nslots, int nthreads, double cut,
               int want_stats, double* n_out, double* SQ_out, double* scal_out, double* rows_out,
               const double* wdir, const double* cw, const double* mu, const double* isd,
               double* ng0_out, double* ng1_out, double* ng2_out, double* ng3_out, double* ng4_out) {
    const int D = 2 * d;
    const int64_t m = hi - lo;
    if (m <= 0 || g_dgemm == nullptr) return 1;
    const bool ng = wdir != nullptr;
    const bool st = want_stats != 0;
    const int64_t nch = (m + chunk - 1) / chunk;
    const int S = (int)std::min<int64_t>(std::max(nslots, 1), nch);
    // layout of one slot
    int64_t o = 0;
    const int64_t o_sc = o;  o += 8;
    const int64_t o_n = o;   o += st ? K : 0;
    const int64_t o_sq = o;  o += st ? (int64_t)K * D : 0;
    const int64_t o_g0 = o;  o += ng ? K : 0;
    const int64_t o_g1 = o;  o += ng ? K : 0;
    const int64_t o_g2 = o;  o += ng ? 2 * (int64_t)K : 0;
    const int64_t o_g3 = o;  o += ng ? 2 * (int64_t)K * D : 0;
    const int64_t o_g4 = o;  o += ng ? (int64_t)K * d : 0;
    const int64_t slot = o;
    if (g_buf.size() < (size_t)S * (size_t)slot) g_buf.resize((size_t)S * (size_t)slot);
    double* buf = g_buf.data();
    const double negcut = -cut;

    // a batch of one slot runs on the calling thread: no thread start-up for small batches
    #pragma omp parallel num_threads(std::max(1, std::min(nthreads, S)))
    {
        static thread_local std::vector<double> tZ, tL, tinv, tss, trest, tmx, ttmp;
        static thread_local std::vector<int> ttop, tsel;
        if (tZ.size() < (size_t)chunk * D) tZ.resize((size_t)chunk * D);
        if (tL.size() < (size_t)chunk * K) tL.resize((size_t)chunk * K);
        if (tinv.size() < (size_t)chunk) { tinv.resize(chunk); tss.resize(chunk); trest.resize(chunk); tmx.resize(chunk); ttop.resize(chunk); }
        if (ttmp.size() < (size_t)K) ttmp.resize(K);
        if (tsel.size() < (size_t)K) tsel.resize(K);
        double* Z = tZ.data();
        double* Lm = tL.data();
        double* vinv = tinv.data();
        double* vss = tss.data();
        double* vrest = trest.data();
        double* vmx = tmx.data();
        double* tmp = ttmp.data();
        int* vtop = ttop.data();
        int* sel = tsel.data();
        char tn = 'N', tt = 'T';
        double one = 1.0, zero = 0.0;
        int Ki = K, Di = D;

        #pragma omp for schedule(dynamic, 1)
        for (int s = 0; s < S; s++) {
            double* b = buf + (size_t)s * (size_t)slot;
            std::memset(b, 0, sizeof(double) * (size_t)slot);
            double* nb = b + o_n;
            double* sq = b + o_sq;
            double* g0 = b + o_g0;
            double* g1 = b + o_g1;
            double* g2 = b + o_g2;
            double* g3 = b + o_g3;
            double* g4 = b + o_g4;
            double ll = 0.0, smax = 0.0, c99 = 0.0, nnz_all = 0.0;
            const int64_t c0 = (int64_t)s * nch / S, c1 = (int64_t)(s + 1) * nch / S;
            for (int64_t ch = c0; ch < c1; ch++) {
                const int64_t a = lo + ch * chunk;
                const int64_t e = std::min(hi, a + (int64_t)chunk);
                int mm = (int)(e - a);
                for (int i = 0; i < mm; i++) {
                    const float* x = X + (size_t)(idx ? idx[a + i] : a + i) * (size_t)d;
                    double* z = Z + (size_t)i * D;
                    for (int j = 0; j < d; j++) {
                        const double v = x[j];
                        z[j] = v * v;
                        z[d + j] = v;
                    }
                }
                // L (mm x K, row-major) = Z (mm x D) @ W (D x K); in column-major terms L' = W' Z'
                g_dgemm(&tn, &tn, &Ki, &mm, &Di, &one, const_cast<double*>(W), &Ki, Z, &Di, &zero, Lm, &Ki);
                int64_t nnz = 0;
                for (int i = 0; i < mm; i++) {
                    double* l = Lm + (size_t)i * K;
                    double mx = -1e300;
                    #pragma omp simd reduction(max : mx)
                    for (int k = 0; k < K; k++) {
                        const double v = l[k] + c[k];
                        l[k] = v;
                        mx = v > mx ? v : mx;
                    }
                    int top = 0;
                    if (ng) {
                        for (int k = 0; k < K; k++)
                            if (l[k] == mx) { top = k; break; }
                    }
                    double ssum = 0.0, rest = 0.0;   // rest: the sum without the top entry, not truncated
                    int cntz = 0;
                    #pragma omp simd reduction(+ : ssum, rest, cntz)
                    for (int k = 0; k < K; k++) {
                        const double t = l[k] - mx;
                        double ev = exp(t < -700.0 ? -700.0 : t);
                        rest += k == top ? 0.0 : ev;
                        ev = t < negcut ? 0.0 : ev;
                        cntz += t < negcut ? 0 : 1;
                        l[k] = ev;
                        ssum += ev;
                    }
                    const double inv = 1.0 / ssum;
                    const double lse = mx + log(ssum);
                    ll += lse;
                    if (rows_out) rows_out[a - lo + i] = lse;
                    c99 += inv > 0.99 ? 1.0 : 0.0;
                    smax += inv;
                    nnz += cntz;
                    vinv[i] = inv;
                    vss[i] = ssum;
                    vrest[i] = rest;
                    vmx[i] = mx;
                    vtop[i] = top;
                    if (st || ng) {
                        #pragma omp simd
                        for (int k = 0; k < K; k++) l[k] *= inv;
                    }
                }
                nnz_all += (double)nnz;
                if (!(st || ng)) continue;
                const bool sparse = nnz * 6 < (int64_t)mm * K;
                if (st && !sparse) {
                    // SQ (K x D, row-major) += L^T Z; in column-major terms SQ' += Z' L
                    g_dgemm(&tn, &tt, &Di, &Ki, &mm, &one, Z, &Di, Lm, &Ki, &one, sq, &Di);
                    for (int i = 0; i < mm; i++) {
                        const double* l = Lm + (size_t)i * K;
                        #pragma omp simd
                        for (int k = 0; k < K; k++) nb[k] += l[k];
                    }
                }
                if (!(ng || (st && sparse))) continue;
                for (int i = 0; i < mm; i++) {
                    const double* l = Lm + (size_t)i * K;
                    const double* z = Z + (size_t)i * D;
                    int cnt = 0;
                    if (st && sparse) {
                        for (int k = 0; k < K; k++) {
                            sel[cnt] = k;
                            cnt += l[k] > 0.0 ? 1 : 0;
                        }
                    }
                    const int top = vtop[i];
                    if (st && sparse) {
                        for (int q = 0; q < cnt; q++) {
                            const int k = sel[q];
                            const double r = l[k];
                            nb[k] += r;
                            double* row = sq + (size_t)k * D;
                            #pragma omp simd
                            for (int j = 0; j < D; j++) row[j] += r * z[j];
                        }
                    }
                    if (ng) {
                        const double inv = vinv[i], ssum = vss[i];
                        // removal cost sum_i [-log(1 - r) - r]. Entries below 1e-6 add under 5e-13 and
                        // are dropped; below 0.05 the series r^2/2 + ... + r^7/7 is exact to 4e-9
                        // relative. The top entry uses 1 - r_top = rest / ssum; when rest underflows
                        // the cost is recomputed from the log-densities (no cap).
                        if (st && sparse) {
                            for (int q = 0; q < cnt; q++) {
                                const int k = sel[q];
                                const double r = l[k];
                                if (k == top || r <= 1e-6) continue;
                                if (r < 0.05)
                                    g0[k] += r * r * (0.5 + r * (1.0 / 3 + r * (0.25 + r * (0.2 + r * (1.0 / 6 + r / 7)))));
                                else
                                    g0[k] += -log1p(-r) - r;
                            }
                        } else {
                            int big = 0;
                            #pragma omp simd reduction(+ : big)
                            for (int k = 0; k < K; k++) {
                                const double r = l[k];
                                const double pol = r * r * (0.5 + r * (1.0 / 3 + r * (0.25 + r * (0.2 + r * (1.0 / 6 + r / 7)))));
                                g0[k] += (r > 1e-6 && r < 0.05) ? pol : 0.0;
                                big += r >= 0.05 ? 1 : 0;
                            }
                            if (big > (l[top] >= 0.05 ? 1 : 0)) {
                                for (int k = 0; k < K; k++) {
                                    const double r = l[k];
                                    if (r >= 0.05 && k != top) g0[k] += -log1p(-r) - r;
                                }
                            }
                        }
                        double cost;
                        if (vrest[i] >= 1e-240) {
                            cost = log(ssum) - log(vrest[i]);
                        } else if (K < 2) {
                            cost = 0.0;
                        } else {
                            // -log(1 - r_top) = l_top - logsumexp of the other log-densities
                            #pragma omp simd
                            for (int k = 0; k < K; k++) tmp[k] = c[k];
                            for (int j = 0; j < D; j++) {
                                const double zj = z[j];
                                const double* wr = W + (size_t)j * K;
                                #pragma omp simd
                                for (int k = 0; k < K; k++) tmp[k] += zj * wr[k];
                            }
                            double m2 = -1e300;
                            for (int k = 0; k < K; k++)
                                if (k != top && tmp[k] > m2) m2 = tmp[k];
                            double s2 = 0.0;
                            for (int k = 0; k < K; k++)
                                if (k != top) s2 += exp(std::max(tmp[k] - m2, -700.0));
                            cost = vmx[i] - m2 - log(s2);
                        }
                        g0[top] += cost - inv;
                        g1[top] += inv;
                        const double* xb = z + d;
                        const double* wd = wdir + (size_t)top * d;
                        double proj = 0.0;
                        #pragma omp simd reduction(+ : proj)
                        for (int j = 0; j < d; j++) proj += xb[j] * wd[j];
                        proj -= cw[top];
                        const int key = 2 * top + (proj > 0.0 ? 1 : 0);
                        g2[key] += inv;
                        double* h = g3 + (size_t)key * D;
                        #pragma omp simd
                        for (int j = 0; j < D; j++) h[j] += inv * z[j];
                        const double w2 = inv * proj;
                        const double* mt = mu + (size_t)top * d;
                        const double* is = isd + (size_t)top * d;
                        double* u = g4 + (size_t)top * d;
                        #pragma omp simd
                        for (int j = 0; j < d; j++) u[j] += w2 * (xb[j] - mt[j]) * is[j];
                    }
                }
            }
            b[o_sc + 0] = ll;
            b[o_sc + 1] = c99;
            b[o_sc + 2] = smax;
            b[o_sc + 3] = nnz_all;
        }
    }

    // add the slots in order (parallel over blocks of elements; the order over slots is fixed)
    auto reduce = [&](double* out, int64_t off, int64_t len) {
        if (out == nullptr || len == 0) return;
        const int64_t B = 4096;
        const int64_t nb_ = (len + B - 1) / B;
        #pragma omp parallel for num_threads(nthreads) schedule(static) if (len * S >= 262144)
        for (int64_t q = 0; q < nb_; q++) {
            const int64_t e0 = q * B, e1 = std::min(len, e0 + B);
            std::memcpy(out + e0, buf + off + e0, sizeof(double) * (size_t)(e1 - e0));
            for (int s = 1; s < S; s++) {
                const double* src = buf + (size_t)s * (size_t)slot + off;
                for (int64_t e = e0; e < e1; e++) out[e] += src[e];
            }
        }
    };
    reduce(scal_out, o_sc, 4);
    if (st) {
        reduce(n_out, o_n, K);
        reduce(SQ_out, o_sq, (int64_t)K * D);
    }
    if (ng) {
        reduce(ng0_out, o_g0, K);
        reduce(ng1_out, o_g1, K);
        reduce(ng2_out, o_g2, 2 * (int64_t)K);
        reduce(ng3_out, o_g3, 2 * (int64_t)K * D);
        reduce(ng4_out, o_g4, (int64_t)K * d);
    }
    return 0;
}

}  // extern "C"
