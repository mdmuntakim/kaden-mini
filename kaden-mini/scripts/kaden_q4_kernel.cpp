// kaden_q4_kernel.cpp — Ultra-fast C++20 Q4_0 KV-cached forward kernel for Kaden Mini .tbin v1.1
// Build: g++ -std=c++20 -O3 -march=native -ffast-math -funroll-loops -fopenmp -fPIC -shared kaden_q4_kernel.cpp -o libkaden_q4.so
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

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

struct Q4Tensor {
    int rows = 0;
    int cols = 0;
    int nblocks = 0;
    std::vector<float> scales;
    std::vector<int8_t> codes;
    bool use_q4 = false;
    std::vector<float> f32;
};

static Q4Tensor make_q4(const uint8_t* raw, int rows, int cols) {
    Q4Tensor t;
    t.rows = rows;
    t.cols = cols;
    t.nblocks = cols / 32;
    t.use_q4 = true;
    t.scales.resize((size_t)rows * t.nblocks);
    t.codes.resize((size_t)rows * cols);
    const size_t stride = 18;
    for (int r = 0; r < rows; ++r) {
        const size_t row_blk = (size_t)r * t.nblocks;
        for (int b = 0; b < t.nblocks; ++b) {
            const uint8_t* blk = raw + (row_blk + b) * stride;
            uint16_t h;
            std::memcpy(&h, blk, 2);
            t.scales[row_blk + b] = fp16_to_fp32(h);
            int8_t* dst = &t.codes[(size_t)r * cols + b * 32];
            const uint8_t* p = blk + 2;
            for (int j = 0; j < 16; ++j) {
                dst[j]      = (int8_t)((p[j] & 0x0Fu) - 8);
                dst[j + 16] = (int8_t)((p[j] >> 4) - 8);
            }
        }
    }
    return t;
}

static Q4Tensor make_f32_mat(const float* src, int rows, int cols) {
    Q4Tensor t;
    t.rows = rows;
    t.cols = cols;
    t.use_q4 = false;
    t.f32.assign(src, src + (size_t)rows * cols);
    return t;
}

static inline void matvec_q4(const Q4Tensor& W, const float* __restrict x, float* __restrict y) {
    const int rows = W.rows;
    const int cols = W.cols;
    const int nblk = W.nblocks;
    if (!W.use_q4) {
        #pragma omp parallel for if(rows >= 256) schedule(static)
        for (int r = 0; r < rows; ++r) {
            const float* wr = &W.f32[(size_t)r * cols];
            float acc = 0.0f;
            for (int c = 0; c < cols; ++c) acc += wr[c] * x[c];
            y[r] = acc;
        }
        return;
    }
    #pragma omp parallel for if(rows >= 512) schedule(static)
    for (int r = 0; r < rows; ++r) {
        const float* sc = &W.scales[(size_t)r * nblk];
        const int8_t* wr = &W.codes[(size_t)r * cols];
        float total = 0.0f;
        for (int b = 0; b < nblk; ++b) {
            const int8_t* wb = wr + b * 32;
            const float* xb = x + b * 32;
            float bsum = 0.0f;
            for (int j = 0; j < 32; ++j) {
                bsum += (float)wb[j] * xb[j];
            }
            total += bsum * sc[b];
        }
        y[r] = total;
    }
}

static inline void embed_row(const Q4Tensor& E, int token_id, float* __restrict out) {
    const int cols = E.cols;
    if (!E.use_q4) {
        std::memcpy(out, &E.f32[(size_t)token_id * cols], (size_t)cols * sizeof(float));
        return;
    }
    const int nblk = E.nblocks;
    const float* sc = &E.scales[(size_t)token_id * nblk];
    const int8_t* er = &E.codes[(size_t)token_id * cols];
    for (int b = 0; b < nblk; ++b) {
        const float s = sc[b];
        const int8_t* eb = er + b * 32;
        float* ob = out + b * 32;
        for (int j = 0; j < 32; ++j) ob[j] = (float)eb[j] * s;
    }
}

static inline void rms_norm(const float* __restrict x, const float* __restrict w, float* __restrict out, int n, float eps = 1e-6f) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / (float)n + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

struct Layer {
    std::vector<float> an, fn, qn, kn;
    Q4Tensor wq, wk, wv, wo, wg, wu, wd;
};

struct KadenEngine {
    int V, H, L, nH, nKV, D, rep, kv_dim, I, Tmax;
    float scale;
    bool tie;
    Q4Tensor tok_emb;
    Q4Tensor lm_head;
    std::vector<float> norm_w;
    std::vector<float> cos_tab, sin_tab;
    std::vector<Layer> layers;
    std::vector<float> k_cache, v_cache;
    std::vector<float> x, h, q, k, v, ctx, out, g, u, scores;
};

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
    m->k_cache.assign(kv_total, 0.0f);
    m->v_cache.assign(kv_total, 0.0f);
    m->x.resize(H); m->h.resize(H); m->q.resize(H);
    m->k.resize(m->kv_dim); m->v.resize(m->kv_dim);
    m->ctx.resize(H); m->out.resize(H);
    m->g.resize(I); m->u.resize(I);
    m->scores.resize(Tmax);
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
    m->norm_w.assign(w, w + m->H);
}

void kaden_set_layer_norms(void* ptr, int layer, const float* an, const float* fn, const float* qn, const float* kn) {
    auto* m = static_cast<KadenEngine*>(ptr);
    auto& ly = m->layers[layer];
    ly.an.assign(an, an + m->H);
    ly.fn.assign(fn, fn + m->H);
    ly.qn.assign(qn, qn + m->D);
    ly.kn.assign(kn, kn + m->D);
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
}

void kaden_step(void* ptr, int token_id, int pos, float* out_logits) {
    auto* m = static_cast<KadenEngine*>(ptr);
    const int H = m->H, L = m->L, nH = m->nH, nKV = m->nKV, D = m->D, rep = m->rep, I = m->I, Tmax = m->Tmax;
    const int halfD = D / 2;
    const int plen = pos + 1;
    const float scale = m->scale;
    const float* c = &m->cos_tab[(size_t)pos * halfD];
    const float* s = &m->sin_tab[(size_t)pos * halfD];

    embed_row(m->tok_emb, token_id, m->x.data());

    for (int i = 0; i < L; ++i) {
        const auto& ly = m->layers[i];
        rms_norm(m->x.data(), ly.an.data(), m->h.data(), H);
        matvec_q4(ly.wq, m->h.data(), m->q.data());
        matvec_q4(ly.wk, m->h.data(), m->k.data());
        matvec_q4(ly.wv, m->h.data(), m->v.data());

        for (int hh = 0; hh < nH; ++hh) {
            float* qh = &m->q[(size_t)hh * D];
            rms_norm(qh, ly.qn.data(), qh, D);
            for (int j = 0; j < halfD; ++j) {
                float x1 = qh[2 * j], x2 = qh[2 * j + 1];
                qh[2 * j]     = x1 * c[j] - x2 * s[j];
                qh[2 * j + 1] = x1 * s[j] + x2 * c[j];
            }
        }
        const size_t layer_off = (size_t)i * nKV * Tmax * D;
        for (int kv = 0; kv < nKV; ++kv) {
            float* kh = &m->k[(size_t)kv * D];
            rms_norm(kh, ly.kn.data(), kh, D);
            for (int j = 0; j < halfD; ++j) {
                float x1 = kh[2 * j], x2 = kh[2 * j + 1];
                kh[2 * j]     = x1 * c[j] - x2 * s[j];
                kh[2 * j + 1] = x1 * s[j] + x2 * c[j];
            }
            std::memcpy(&m->k_cache[layer_off + ((size_t)kv * Tmax + pos) * D], kh, (size_t)D * sizeof(float));
            std::memcpy(&m->v_cache[layer_off + ((size_t)kv * Tmax + pos) * D], &m->v[(size_t)kv * D], (size_t)D * sizeof(float));
        }

        for (int hh = 0; hh < nH; ++hh) {
            int kv = hh / rep;
            const float* qh = &m->q[(size_t)hh * D];
            const float* kc_base = &m->k_cache[layer_off + (size_t)kv * Tmax * D];
            const float* vc_base = &m->v_cache[layer_off + (size_t)kv * Tmax * D];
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
            float* ch = &m->ctx[(size_t)hh * D];
            std::memset(ch, 0, (size_t)D * sizeof(float));
            for (int t = 0; t < plen; ++t) {
                float w = m->scores[t] * inv_sum;
                const float* vt = vc_base + (size_t)t * D;
                for (int d = 0; d < D; ++d) ch[d] += w * vt[d];
            }
        }

        matvec_q4(ly.wo, m->ctx.data(), m->out.data());
        for (int d = 0; d < H; ++d) m->x[d] += m->out[d];

        rms_norm(m->x.data(), ly.fn.data(), m->h.data(), H);
        matvec_q4(ly.wg, m->h.data(), m->g.data());
        matvec_q4(ly.wu, m->h.data(), m->u.data());
        for (int j = 0; j < I; ++j) {
            float gv = m->g[j];
            if (gv > 40.0f) gv = 40.0f;
            else if (gv < -40.0f) gv = -40.0f;
            m->g[j] = (gv / (1.0f + std::exp(-gv))) * m->u[j];
        }
        matvec_q4(ly.wd, m->g.data(), m->out.data());
        for (int d = 0; d < H; ++d) m->x[d] += m->out[d];
    }

    rms_norm(m->x.data(), m->norm_w.data(), m->h.data(), H);
    matvec_q4(m->tie ? m->tok_emb : m->lm_head, m->h.data(), out_logits);
}

void kaden_prefill(void* ptr, const int* tokens, int n_tokens, float* out_logits) {
    for (int i = 0; i < n_tokens; ++i) kaden_step(ptr, tokens[i], i, out_logits);
}

}
