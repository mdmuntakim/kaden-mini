// kaden_q4_kernel.cpp (v3) — Packed Q4_0 x Q8_0 AVX2 _mm256_maddubs_epi16 kernel for Kaden Mini .tbin v1.1
// Exact zero-overflow math: sum((w_u - 8) * x_i8) = sum(w_u * x_i8) - 8 * sum(x_i8)
// Keeps weights in packed 4-bit nibbles (5.0 MB total for 10M model, fits in CPU L2/L3 cache!).
// Build: g++ -std=c++20 -O3 -mavx2 -mfma -ffast-math -funroll-loops -fopenmp -fPIC -shared kaden_q4_kernel.cpp -o libkaden_q4.so
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define KADEN_HAS_AVX2 1
#else
#define KADEN_HAS_AVX2 0
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

template <typename T>
struct AlignedBuf {
    T* ptr = nullptr;
    size_t n = 0;
    AlignedBuf() = default;
    ~AlignedBuf() { if (ptr) std::free(ptr); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), n(o.n) { o.ptr = nullptr; o.n = 0; }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) { if (ptr) std::free(ptr); ptr = o.ptr; n = o.n; o.ptr = nullptr; o.n = 0; }
        return *this;
    }
    void alloc(size_t count) {
        if (ptr) std::free(ptr);
        n = count;
        size_t bytes = ((count * sizeof(T)) + 63u) & ~size_t(63u);
        if (bytes == 0) bytes = 64;
        void* p = nullptr;
        if (posix_memalign(&p, 64, bytes) != 0) std::abort();
        ptr = static_cast<T*>(p);
    }
    T* data() { return ptr; }
    const T* data() const { return ptr; }
    T& operator[](size_t i) { return ptr[i]; }
    const T& operator[](size_t i) const { return ptr[i]; }
};

struct Q4Tensor {
    int rows = 0;
    int cols = 0;
    int nblocks = 0;
    bool use_q4 = false;
    AlignedBuf<float> scales;
    AlignedBuf<uint8_t> packed;
    AlignedBuf<float> f32;
};

static Q4Tensor make_q4(const uint8_t* raw, int rows, int cols) {
    Q4Tensor t;
    t.rows = rows; t.cols = cols; t.nblocks = cols / 32; t.use_q4 = true;
    t.scales.alloc((size_t)rows * t.nblocks);
    t.packed.alloc((size_t)rows * t.nblocks * 16);
    const size_t stride = 18;
    for (int r = 0; r < rows; ++r) {
        const size_t rb = (size_t)r * t.nblocks;
        for (int b = 0; b < t.nblocks; ++b) {
            const uint8_t* blk = raw + (rb + b) * stride;
            uint16_t h;
            std::memcpy(&h, blk, 2);
            t.scales[rb + b] = fp16_to_fp32(h);
            std::memcpy(t.packed.data() + (rb + b) * 16, blk + 2, 16);
        }
    }
    return t;
}

static Q4Tensor make_f32_mat(const float* src, int rows, int cols) {
    Q4Tensor t;
    t.rows = rows; t.cols = cols; t.use_q4 = false;
    t.f32.alloc((size_t)rows * cols);
    std::memcpy(t.f32.data(), src, (size_t)rows * cols * sizeof(float));
    return t;
}

static Q4Tensor concat_q4(const Q4Tensor& a, const Q4Tensor& b, const Q4Tensor* c = nullptr) {
    Q4Tensor out;
    out.cols = a.cols;
    out.rows = a.rows + b.rows + (c ? c->rows : 0);
    out.nblocks = a.nblocks;
    out.use_q4 = a.use_q4;
    if (out.use_q4) {
        out.scales.alloc((size_t)out.rows * out.nblocks);
        out.packed.alloc((size_t)out.rows * out.nblocks * 16);
        size_t off_s = 0, off_p = 0;
        auto cp = [&](const Q4Tensor& src) {
            size_t ns = (size_t)src.rows * src.nblocks;
            size_t np = ns * 16;
            std::memcpy(out.scales.data() + off_s, src.scales.data(), ns * sizeof(float));
            std::memcpy(out.packed.data() + off_p, src.packed.data(), np);
            off_s += ns; off_p += np;
        };
        cp(a); cp(b); if (c) cp(*c);
    } else {
        out.f32.alloc((size_t)out.rows * out.cols);
        size_t off = 0;
        auto cp = [&](const Q4Tensor& src) {
            size_t n = (size_t)src.rows * src.cols;
            std::memcpy(out.f32.data() + off, src.f32.data(), n * sizeof(float));
            off += n;
        };
        cp(a); cp(b); if (c) cp(*c);
    }
    return out;
}

struct Q8Vec {
    AlignedBuf<int8_t> q;
    AlignedBuf<float> scales;
    AlignedBuf<int32_t> neg8_sum;
    void alloc(int max_cols) {
        int nb = (max_cols + 31) / 32;
        q.alloc((size_t)nb * 32);
        scales.alloc(nb);
        neg8_sum.alloc(nb);
    }
    inline void quantize(const float* __restrict x, int nblocks) {
        for (int b = 0; b < nblocks; ++b) {
            const float* xb = x + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                float a = std::fabs(xb[j]);
                if (a > amax) amax = a;
            }
            float sc = amax / 127.0f;
            float inv = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
            int8_t* qb = q.data() + b * 32;
            int32_t sum = 0;
            for (int j = 0; j < 32; ++j) {
                int v = (int)std::lrintf(xb[j] * inv);
                if (v > 127) v = 127;
                else if (v < -127) v = -127;
                qb[j] = (int8_t)v;
                sum += v;
            }
            scales[b] = sc;
            neg8_sum[b] = -8 * sum;
        }
    }
};

#if KADEN_HAS_AVX2
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
    return _mm_cvtsi128_si32(lo);
}

static inline void matvec_q4_q8_rows_avx2(
    const Q4Tensor& W, const Q8Vec& xv, float* __restrict y, int r_begin, int r_end
) {
    const int nblk = W.nblocks;
    const size_t row_p = (size_t)nblk * 16;
    const uint8_t* packed = W.packed.data();
    const float* wsc = W.scales.data();
    const int8_t* xq = xv.q.data();
    const float* xsc = xv.scales.data();
    const int32_t* n8s = xv.neg8_sum.data();
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    int r = r_begin;
    for (; r + 3 < r_end; r += 4) {
        const uint8_t* p0 = packed + (size_t)r * row_p;
        const uint8_t* p1 = p0 + row_p;
        const uint8_t* p2 = p1 + row_p;
        const uint8_t* p3 = p2 + row_p;
        const float* s0 = wsc + (size_t)r * nblk;
        const float* s1 = s0 + nblk;
        const float* s2 = s1 + nblk;
        const float* s3 = s2 + nblk;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int b = 0; b < nblk; ++b) {
            const __m256i xv256 = _mm256_loadu_si256((const __m256i*)(xq + b * 32));
            const float xs = xsc[b];
            const int32_t corr = n8s[b];
            const int off = b * 16;

            auto dot32 = [&](const uint8_t* pb) -> int32_t {
                __m128i raw = _mm_loadu_si128((const __m128i*)pb);
                __m128i lo = _mm_and_si128(raw, mask0f);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                __m256i wu = _mm256_set_m128i(hi, lo);
                __m256i prod16 = _mm256_maddubs_epi16(wu, xv256);
                __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
                return hsum256_epi32(prod32) + corr;
            };
            acc0 += (float)dot32(p0 + off) * (s0[b] * xs);
            acc1 += (float)dot32(p1 + off) * (s1[b] * xs);
            acc2 += (float)dot32(p2 + off) * (s2[b] * xs);
            acc3 += (float)dot32(p3 + off) * (s3[b] * xs);
        }
        y[r]     = acc0;
        y[r + 1] = acc1;
        y[r + 2] = acc2;
        y[r + 3] = acc3;
    }
    for (; r < r_end; ++r) {
        const uint8_t* p0 = packed + (size_t)r * row_p;
        const float* s0 = wsc + (size_t)r * nblk;
        float acc0 = 0.0f;
        for (int b = 0; b < nblk; ++b) {
            const __m256i xv256 = _mm256_loadu_si256((const __m256i*)(xq + b * 32));
            __m128i raw = _mm_loadu_si128((const __m128i*)(p0 + b * 16));
            __m128i lo = _mm_and_si128(raw, mask0f);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
            __m256i wu = _mm256_set_m128i(hi, lo);
            __m256i prod16 = _mm256_maddubs_epi16(wu, xv256);
            __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
            acc0 += (float)(hsum256_epi32(prod32) + n8s[b]) * (s0[b] * xsc[b]);
        }
        y[r] = acc0;
    }
}
#endif

static inline void matvec_q4(const Q4Tensor& W, const float* __restrict x, Q8Vec& xv, float* __restrict y) {
    const int rows = W.rows;
    const int cols = W.cols;
    if (!W.use_q4) {
        #pragma omp parallel for if(rows >= 1024) schedule(static)
        for (int r = 0; r < rows; ++r) {
            const float* wr = W.f32.data() + (size_t)r * cols;
            float acc = 0.0f;
            for (int c = 0; c < cols; ++c) acc += wr[c] * x[c];
            y[r] = acc;
        }
        return;
    }
#if KADEN_HAS_AVX2
    xv.quantize(x, W.nblocks);
    if (rows >= 1024) {
        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            const int nt  = omp_get_num_threads();
            const int chunk = ((rows + nt - 1) / nt + 3) & ~3;
            const int r0 = tid * chunk;
            const int r1 = std::min(rows, r0 + chunk);
            if (r0 < r1) matvec_q4_q8_rows_avx2(W, xv, y, r0, r1);
        }
    } else {
        matvec_q4_q8_rows_avx2(W, xv, y, 0, rows);
    }
#else
    const int nblk = W.nblocks;
    for (int r = 0; r < rows; ++r) {
        const float* sc = W.scales.data() + (size_t)r * nblk;
        const uint8_t* pr = W.packed.data() + (size_t)r * nblk * 16;
        float total = 0.0f;
        for (int b = 0; b < nblk; ++b) {
            const uint8_t* pb = pr + b * 16;
            const float* xb = x + b * 32;
            float bsum = 0.0f;
            for (int j = 0; j < 16; ++j) {
                bsum += (float)((int)(pb[j] & 0x0Fu) - 8) * xb[j];
                bsum += (float)((int)(pb[j] >> 4) - 8) * xb[j + 16];
            }
            total += bsum * sc[b];
        }
        y[r] = total;
    }
#endif
}

static inline void embed_row(const Q4Tensor& E, int token_id, float* __restrict out) {
    const int cols = E.cols;
    if (!E.use_q4) {
        std::memcpy(out, E.f32.data() + (size_t)token_id * cols, (size_t)cols * sizeof(float));
        return;
    }
    const int nblk = E.nblocks;
    const float* sc = E.scales.data() + (size_t)token_id * nblk;
    const uint8_t* pr = E.packed.data() + (size_t)token_id * nblk * 16;
    for (int b = 0; b < nblk; ++b) {
        const float s = sc[b];
        const uint8_t* pb = pr + b * 16;
        float* ob = out + b * 32;
        for (int j = 0; j < 16; ++j) {
            ob[j]      = (float)((int)(pb[j] & 0x0Fu) - 8) * s;
            ob[j + 16] = (float)((int)(pb[j] >> 4) - 8) * s;
        }
    }
}

static inline void rms_norm(const float* __restrict x, const float* __restrict w, float* __restrict out, int n, float eps = 1e-6f) {
    float ss = 0.0f;
#if KADEN_HAS_AVX2
    int i = 0;
    __m256 acc = _mm256_setzero_ps();
    for (; i + 7 < n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    ss = hsum256_ps(acc);
    for (; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / (float)n + eps);
    __m256 inv_v = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), inv_v), _mm256_loadu_ps(w + i)));
    }
    for (; i < n; ++i) out[i] = x[i] * inv * w[i];
#else
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / (float)n + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
#endif
}

struct Layer {
    AlignedBuf<float> an, fn, qn, kn;
    Q4Tensor wq, wk, wv, wo, wg, wu, wd;
    Q4Tensor wqkv, wgu;
    bool fused = false;
};

struct KadenEngine {
    int V, H, L, nH, nKV, D, rep, kv_dim, I, Tmax;
    float scale;
    bool tie;
    Q4Tensor tok_emb;
    Q4Tensor lm_head;
    AlignedBuf<float> norm_w;
    std::vector<float> cos_tab, sin_tab;
    std::vector<Layer> layers;
    AlignedBuf<float> k_cache, v_cache;
    AlignedBuf<float> x, h, qkv, gu, ctx, out, scores;
    Q8Vec q8_scratch;
};

static inline void ensure_fused(Layer& ly) {
    if (!ly.fused && ly.wq.rows > 0 && ly.wk.rows > 0 && ly.wv.rows > 0 && ly.wg.rows > 0 && ly.wu.rows > 0) {
        ly.wqkv = concat_q4(ly.wq, ly.wk, &ly.wv);
        ly.wgu  = concat_q4(ly.wg, ly.wu, nullptr);
        ly.fused = true;
    }
}

static void kaden_step_internal(KadenEngine* m, int token_id, int pos, float* out_logits, bool need_logits) {
    const int H = m->H, L = m->L, nH = m->nH, nKV = m->nKV, D = m->D, rep = m->rep, I = m->I, Tmax = m->Tmax;
    const int kv_dim = m->kv_dim;
    const int halfD = D / 2;
    const int plen = pos + 1;
    const float scale = m->scale;
    const float* c = &m->cos_tab[(size_t)pos * halfD];
    const float* s = &m->sin_tab[(size_t)pos * halfD];

    embed_row(m->tok_emb, token_id, m->x.data());

    for (int i = 0; i < L; ++i) {
        auto& ly = m->layers[i];
        ensure_fused(ly);
        rms_norm(m->x.data(), ly.an.data(), m->h.data(), H);
        matvec_q4(ly.wqkv, m->h.data(), m->q8_scratch, m->qkv.data());

        float* q_ptr = m->qkv.data();
        float* k_ptr = q_ptr + H;
        float* v_ptr = k_ptr + kv_dim;

        for (int hh = 0; hh < nH; ++hh) {
            float* qh = q_ptr + (size_t)hh * D;
            rms_norm(qh, ly.qn.data(), qh, D);
            for (int j = 0; j < halfD; ++j) {
                float x1 = qh[2 * j], x2 = qh[2 * j + 1];
                qh[2 * j]     = x1 * c[j] - x2 * s[j];
                qh[2 * j + 1] = x1 * s[j] + x2 * c[j];
            }
        }
        const size_t layer_off = (size_t)i * nKV * Tmax * D;
        for (int kv = 0; kv < nKV; ++kv) {
            float* kh = k_ptr + (size_t)kv * D;
            rms_norm(kh, ly.kn.data(), kh, D);
            for (int j = 0; j < halfD; ++j) {
                float x1 = kh[2 * j], x2 = kh[2 * j + 1];
                kh[2 * j]     = x1 * c[j] - x2 * s[j];
                kh[2 * j + 1] = x1 * s[j] + x2 * c[j];
            }
            std::memcpy(m->k_cache.data() + layer_off + ((size_t)kv * Tmax + pos) * D, kh, (size_t)D * sizeof(float));
            std::memcpy(m->v_cache.data() + layer_off + ((size_t)kv * Tmax + pos) * D, v_ptr + (size_t)kv * D, (size_t)D * sizeof(float));
        }

        for (int hh = 0; hh < nH; ++hh) {
            int kv = hh / rep;
            const float* qh = q_ptr + (size_t)hh * D;
            const float* kc_base = m->k_cache.data() + layer_off + (size_t)kv * Tmax * D;
            const float* vc_base = m->v_cache.data() + layer_off + (size_t)kv * Tmax * D;
            float max_s = -1e30f;
            for (int t = 0; t < plen; ++t) {
                const float* kt = kc_base + (size_t)t * D;
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += qh[d] * kt[d];
                dot *= scale;
                m->scores[t] = dot;
                if (dot > max_s) max_s = dot;
            }
            float sum_e = 0.0f;
            for (int t = 0; t < plen; ++t) {
                float e = std::exp(m->scores[t] - max_s);
                m->scores[t] = e;
                sum_e += e;
            }
            float inv_sum = 1.0f / sum_e;
            float* ch = m->ctx.data() + (size_t)hh * D;
            std::memset(ch, 0, (size_t)D * sizeof(float));
            for (int t = 0; t < plen; ++t) {
                float w = m->scores[t] * inv_sum;
                const float* vt = vc_base + (size_t)t * D;
                for (int d = 0; d < D; ++d) ch[d] += w * vt[d];
            }
        }

        matvec_q4(ly.wo, m->ctx.data(), m->q8_scratch, m->out.data());
        for (int d = 0; d < H; ++d) m->x[d] += m->out[d];

        rms_norm(m->x.data(), ly.fn.data(), m->h.data(), H);
        matvec_q4(ly.wgu, m->h.data(), m->q8_scratch, m->gu.data());
        float* g_ptr = m->gu.data();
        float* u_ptr = g_ptr + I;
        for (int j = 0; j < I; ++j) {
            float gv = g_ptr[j];
            if (gv > 40.0f) gv = 40.0f;
            else if (gv < -40.0f) gv = -40.0f;
            g_ptr[j] = (gv / (1.0f + std::exp(-gv))) * u_ptr[j];
        }
        matvec_q4(ly.wd, g_ptr, m->q8_scratch, m->out.data());
        for (int d = 0; d < H; ++d) m->x[d] += m->out[d];
    }

    if (need_logits) {
        rms_norm(m->x.data(), m->norm_w.data(), m->h.data(), H);
        matvec_q4(m->tie ? m->tok_emb : m->lm_head, m->h.data(), m->q8_scratch, out_logits);
    }
}

extern "C" {

void* kaden_create(int V, int H, int L, int nH, int nKV, int I, int Tmax, int tie, float rope_theta) {
    auto* m = new KadenEngine();
    m->V = V; m->H = H; m->L = L; m->nH = nH; m->nKV = nKV;
    m->D = H / nH; m->rep = nH / nKV; m->kv_dim = nKV * m->D;
    m->I = I; m->Tmax = Tmax; m->tie = (tie != 0);
    m->scale = 1.0f / std::sqrt((float)m->D);
    m->layers.resize(L);

    int halfD = m->D / 2;
    m->cos_tab.resize((size_t)Tmax * halfD);
    m->sin_tab.resize((size_t)Tmax * halfD);
    for (int p = 0; p < Tmax; ++p) {
        for (int j = 0; j < halfD; ++j) {
            float freq = 1.0f / std::pow(rope_theta, (float)(2 * j) / (float)m->D);
            float ang = (float)p * freq;
            m->cos_tab[(size_t)p * halfD + j] = std::cos(ang);
            m->sin_tab[(size_t)p * halfD + j] = std::sin(ang);
        }
    }

    size_t kv_total = (size_t)L * nKV * Tmax * m->D;
    m->k_cache.alloc(kv_total); std::memset(m->k_cache.data(), 0, kv_total * sizeof(float));
    m->v_cache.alloc(kv_total); std::memset(m->v_cache.data(), 0, kv_total * sizeof(float));
    m->x.alloc(H); m->h.alloc(H);
    m->qkv.alloc(H + 2 * m->kv_dim);
    m->gu.alloc(2 * I);
    m->ctx.alloc(H); m->out.alloc(H);
    m->scores.alloc(Tmax);
    m->q8_scratch.alloc(std::max(H, I));
    return m;
}

void kaden_destroy(void* ptr) { delete static_cast<KadenEngine*>(ptr); }

void kaden_set_tok_emb(void* ptr, const void* data, int is_q4) {
    auto* m = static_cast<KadenEngine*>(ptr);
    m->tok_emb = is_q4 ? make_q4((const uint8_t*)data, m->V, m->H) : make_f32_mat((const float*)data, m->V, m->H);
}

void kaden_set_lm_head(void* ptr, const void* data, int is_q4) {
    auto* m = static_cast<KadenEngine*>(ptr);
    m->lm_head = is_q4 ? make_q4((const uint8_t*)data, m->V, m->H) : make_f32_mat((const float*)data, m->V, m->H);
}

void kaden_set_norm(void* ptr, const float* w) {
    auto* m = static_cast<KadenEngine*>(ptr);
    m->norm_w.alloc(m->H);
    std::memcpy(m->norm_w.data(), w, (size_t)m->H * sizeof(float));
}

void kaden_set_layer_norms(void* ptr, int layer, const float* an, const float* fn, const float* qn, const float* kn) {
    auto* m = static_cast<KadenEngine*>(ptr);
    auto& ly = m->layers[layer];
    ly.an.alloc(m->H); std::memcpy(ly.an.data(), an, (size_t)m->H * sizeof(float));
    ly.fn.alloc(m->H); std::memcpy(ly.fn.data(), fn, (size_t)m->H * sizeof(float));
    ly.qn.alloc(m->D); std::memcpy(ly.qn.data(), qn, (size_t)m->D * sizeof(float));
    ly.kn.alloc(m->D); std::memcpy(ly.kn.data(), kn, (size_t)m->D * sizeof(float));
}

void kaden_set_layer_mat(void* ptr, int layer, int which, const void* data, int is_q4) {
    auto* m = static_cast<KadenEngine*>(ptr);
    auto& ly = m->layers[layer];
    int rows = 0, cols = 0;
    Q4Tensor* dst = nullptr;
    switch (which) {
        case 0: dst = &ly.wq; rows = m->H; cols = m->H; break;
        case 1: dst = &ly.wk; rows = m->kv_dim; cols = m->H; break;
        case 2: dst = &ly.wv; rows = m->kv_dim; cols = m->H; break;
        case 3: dst = &ly.wo; rows = m->H; cols = m->H; break;
        case 4: dst = &ly.wg; rows = m->I; cols = m->H; break;
        case 5: dst = &ly.wu; rows = m->I; cols = m->H; break;
        case 6: dst = &ly.wd; rows = m->H; cols = m->I; break;
        default: return;
    }
    *dst = is_q4 ? make_q4((const uint8_t*)data, rows, cols) : make_f32_mat((const float*)data, rows, cols);
    ly.fused = false;
}

void kaden_step(void* ptr, int token_id, int pos, float* out_logits) {
    kaden_step_internal(static_cast<KadenEngine*>(ptr), token_id, pos, out_logits, true);
}

void kaden_prefill(void* ptr, const int* tokens, int n_tokens, float* out_logits) {
    auto* m = static_cast<KadenEngine*>(ptr);
    for (int i = 0; i < n_tokens; ++i) {
        kaden_step_internal(m, tokens[i], i, out_logits, i == n_tokens - 1);
    }
}

}
