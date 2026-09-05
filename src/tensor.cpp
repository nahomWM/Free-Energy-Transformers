#include "fet/tensor.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace fet {

Tensor::Tensor(std::vector<int> shape_, float fill) : shape(std::move(shape_)) {
    size_t n = numel();
    data.assign(n, fill);
}

size_t Tensor::numel() const {
    if (shape.empty()) return 0;
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    return n;
}

int Tensor::size(int dim) const {
    if (dim < 0) dim += ndim();
    return shape.at(static_cast<size_t>(dim));
}

Tensor Tensor::zeros(std::vector<int> shape) {
    return Tensor(std::move(shape), 0.0f);
}

Tensor Tensor::ones(std::vector<int> shape) {
    return Tensor(std::move(shape), 1.0f);
}

Tensor Tensor::randn(std::vector<int> shape, std::mt19937& rng, float mean, float std) {
    Tensor t(std::move(shape));
    std::normal_distribution<float> dist(mean, std);
    for (float& v : t.data) v = dist(rng);
    return t;
}

Tensor Tensor::xavier_uniform(std::vector<int> shape, std::mt19937& rng) {
    Tensor t(std::move(shape));
    int fan_in = t.shape.size() >= 2 ? t.shape[1] : t.shape[0];
    int fan_out = t.shape[0];
    float bound = std::sqrt(6.0f / static_cast<float>(fan_in + fan_out));
    std::uniform_real_distribution<float> dist(-bound, bound);
    for (float& v : t.data) v = dist(rng);
    return t;
}

Tensor Tensor::view(std::vector<int> new_shape) const {
    size_t expected = numel();
    int neg_idx = -1;
    size_t known = 1;
    for (size_t i = 0; i < new_shape.size(); ++i) {
        if (new_shape[i] == -1) {
            neg_idx = static_cast<int>(i);
        } else {
            known *= static_cast<size_t>(new_shape[i]);
        }
    }
    if (neg_idx >= 0) {
        new_shape[neg_idx] = static_cast<int>(expected / known);
    }
    Tensor out = *this;
    out.shape = std::move(new_shape);
    assert(out.numel() == expected);
    return out;
}

Tensor Tensor::operator+(const Tensor& other) const {
    assert(data.size() == other.data.size());
    Tensor out(shape);
    const size_t n = data.size();
    #pragma omp parallel for schedule(static) if(n > 4096)
    for (size_t i = 0; i < n; ++i) {
        out.data[i] = data[i] + other.data[i];
    }
    return out;
}

Tensor Tensor::operator-(const Tensor& other) const {
    assert(data.size() == other.data.size());
    Tensor out(shape);
    const size_t n = data.size();
    #pragma omp parallel for schedule(static) if(n > 4096)
    for (size_t i = 0; i < n; ++i) {
        out.data[i] = data[i] - other.data[i];
    }
    return out;
}

Tensor Tensor::operator*(float scalar) const {
    Tensor out(shape);
    const size_t n = data.size();
    #pragma omp parallel for schedule(static) if(n > 4096)
    for (size_t i = 0; i < n; ++i) {
        out.data[i] = data[i] * scalar;
    }
    return out;
}

Tensor& Tensor::add_scaled_(const Tensor& other, float scale) {
    assert(data.size() == other.data.size());
    const size_t n = data.size();
    #pragma omp parallel for schedule(static) if(n > 4096)
    for (size_t i = 0; i < n; ++i) {
        data[i] += scale * other.data[i];
    }
    return *this;
}

Tensor& Tensor::clamp_(float min_val, float max_val) {
    const size_t n = data.size();
    #pragma omp parallel for schedule(static) if(n > 4096)
    for (size_t i = 0; i < n; ++i) {
        data[i] = std::clamp(data[i], min_val, max_val);
    }
    return *this;
}

Tensor Tensor::clamped(float min_val, float max_val) const {
    Tensor out = *this;
    out.clamp_(min_val, max_val);
    return out;
}

float Tensor::mean() const {
    if (data.empty()) return 0.0f;
    return sum() / static_cast<float>(data.size());
}

float Tensor::sum() const {
    double s = 0.0;
    const size_t n = data.size();
    #pragma omp parallel for reduction(+:s) schedule(static) if(n > 4096)
    for (size_t i = 0; i < n; ++i) {
        s += static_cast<double>(data[i]);
    }
    return static_cast<float>(s);
}

void Tensor::save(std::ofstream& os) const {
    uint32_t ndim_u = static_cast<uint32_t>(shape.size());
    os.write(reinterpret_cast<const char*>(&ndim_u), sizeof(ndim_u));
    for (int d : shape) {
        int32_t d32 = d;
        os.write(reinterpret_cast<const char*>(&d32), sizeof(d32));
    }
    if (!data.empty()) {
        os.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
    }
}

Tensor Tensor::load(std::ifstream& is) {
    uint32_t ndim_u = 0;
    is.read(reinterpret_cast<char*>(&ndim_u), sizeof(ndim_u));
    std::vector<int> s(ndim_u);
    for (uint32_t i = 0; i < ndim_u; ++i) {
        int32_t d32 = 0;
        is.read(reinterpret_cast<char*>(&d32), sizeof(d32));
        s[i] = d32;
    }
    Tensor t(s);
    if (!t.data.empty()) {
        is.read(reinterpret_cast<char*>(t.data.data()), t.data.size() * sizeof(float));
    }
    return t;
}

Tensor matmul_2d(const Tensor& A, const Tensor& B) {
    assert(A.ndim() == 2 && B.ndim() == 2);
    int M = A.shape[0];
    int K = A.shape[1];
    int N = B.shape[1];
    assert(B.shape[0] == K);
    Tensor C({M, N}, 0.0f);
    #pragma omp parallel for schedule(static) if(M * N > 1024)
    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            float a_ik = A.data[i * K + k];
            for (int j = 0; j < N; ++j) {
                C.data[i * N + j] += a_ik * B.data[k * N + j];
            }
        }
    }
    return C;
}

Tensor matmul_2d_trans_b(const Tensor& A, const Tensor& B) {
    assert(A.ndim() == 2 && B.ndim() == 2);
    int M = A.shape[0];
    int K = A.shape[1];
    int N = B.shape[0];
    assert(B.shape[1] == K);
    Tensor C({M, N}, 0.0f);
    #pragma omp parallel for collapse(2) schedule(static) if(M * N > 1024)
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            const float* a_row = &A.data[i * K];
            const float* b_row = &B.data[j * K];
            #pragma omp simd reduction(+:acc)
            for (int k = 0; k < K; ++k) {
                acc += a_row[k] * b_row[k];
            }
            C.data[i * N + j] = acc;
        }
    }
    return C;
}

Tensor matmul_3d_2d(const Tensor& A, const Tensor& W) {
    // A: [B, S, I], W: [O, I] -> [B, S, O]
    assert(A.ndim() == 3 && W.ndim() == 2);
    int B = A.shape[0], S = A.shape[1], I = A.shape[2];
    int O = W.shape[0];
    assert(W.shape[1] == I);
    int M = B * S;
    Tensor C({B, S, O}, 0.0f);

    constexpr int BM = 32;
    constexpr int BO = 32;
    constexpr int BI = 64;

    #pragma omp parallel for collapse(2) schedule(static) if(M * O > 1024)
    for (int m0 = 0; m0 < M; m0 += BM) {
        for (int o0 = 0; o0 < O; o0 += BO) {
            int m_end = std::min(m0 + BM, M);
            int o_end = std::min(o0 + BO, O);
            for (int i0 = 0; i0 < I; i0 += BI) {
                int i_end = std::min(i0 + BI, I);
                for (int m = m0; m < m_end; ++m) {
                    const float* a_row = &A.data[m * I];
                    float* c_row = &C.data[m * O];
                    for (int o = o0; o < o_end; ++o) {
                        const float* w_row = &W.data[o * I];
                        float acc = 0.0f;
                        #pragma omp simd reduction(+:acc)
                        for (int i = i0; i < i_end; ++i) {
                            acc += a_row[i] * w_row[i];
                        }
                        c_row[o] += acc;
                    }
                }
            }
        }
    }
    return C;
}

Tensor matmul_3d_2d_no_trans(const Tensor& A, const Tensor& W) {
    // A: [B, S, O], W: [O, I] -> [B, S, I]
    assert(A.ndim() == 3 && W.ndim() == 2);
    int B = A.shape[0], S = A.shape[1], O = A.shape[2];
    int I = W.shape[1];
    assert(W.shape[0] == O);
    int M = B * S;
    Tensor C({B, S, I}, 0.0f);

    constexpr int BM = 32;
    constexpr int BI = 64;

    #pragma omp parallel for collapse(2) schedule(static) if(M * I > 1024)
    for (int m0 = 0; m0 < M; m0 += BM) {
        for (int i0 = 0; i0 < I; i0 += BI) {
            int m_end = std::min(m0 + BM, M);
            int i_end = std::min(i0 + BI, I);
            for (int m = m0; m < m_end; ++m) {
                float* c_row = &C.data[m * I];
                const float* a_row = &A.data[m * O];
                for (int o = 0; o < O; ++o) {
                    float a_mo = a_row[o];
                    const float* w_row = &W.data[o * I];
                    #pragma omp simd
                    for (int i = i0; i < i_end; ++i) {
                        c_row[i] += a_mo * w_row[i];
                    }
                }
            }
        }
    }
    return C;
}

Tensor linear_forward(const Tensor& x, const Tensor& W, const Tensor& b, bool has_bias) {
    Tensor out = matmul_3d_2d(x, W);
    if (has_bias) {
        int B = out.shape[0], S = out.shape[1], O = out.shape[2];
        int M = B * S;
        #pragma omp parallel for schedule(static) if(M * O > 4096)
        for (int m = 0; m < M; ++m) {
            float* row = &out.data[m * O];
            for (int o = 0; o < O; ++o) {
                row[o] += b.data[o];
            }
        }
    }
    return out;
}

Tensor gelu(const Tensor& x) {
    Tensor out(x.shape);
    const float kSqrt2OverPi = 0.7978845608f;
    const float kCoeff = 0.044715f;
    const size_t n = x.data.size();
    #pragma omp parallel for schedule(static) if(n > 4096)
    for (size_t i = 0; i < n; ++i) {
        float v = x.data[i];
        float inner = kSqrt2OverPi * (v + kCoeff * v * v * v);
        out.data[i] = 0.5f * v * (1.0f + std::tanh(inner));
    }
    return out;
}

Tensor softmax_last(const Tensor& x) {
    Tensor out(x.shape);
    int D = x.shape.back();
    int M = static_cast<int>(x.numel() / D);
    #pragma omp parallel for schedule(static) if(M > 64)
    for (int m = 0; m < M; ++m) {
        const float* in_row = &x.data[m * D];
        float* out_row = &out.data[m * D];
        float max_v = -std::numeric_limits<float>::infinity();
        for (int d = 0; d < D; ++d) max_v = std::max(max_v, in_row[d]);
        float sum_exp = 0.0f;
        for (int d = 0; d < D; ++d) {
            float e = std::exp(in_row[d] - max_v);
            out_row[d] = e;
            sum_exp += e;
        }
        float inv = 1.0f / (sum_exp + 1e-12f);
        for (int d = 0; d < D; ++d) out_row[d] *= inv;
    }
    return out;
}

Tensor log_softmax_last(const Tensor& x) {
    Tensor out(x.shape);
    int D = x.shape.back();
    int M = static_cast<int>(x.numel() / D);
    #pragma omp parallel for schedule(static) if(M > 64)
    for (int m = 0; m < M; ++m) {
        const float* in_row = &x.data[m * D];
        float* out_row = &out.data[m * D];
        float max_v = -std::numeric_limits<float>::infinity();
        for (int d = 0; d < D; ++d) max_v = std::max(max_v, in_row[d]);
        float sum_exp = 0.0f;
        for (int d = 0; d < D; ++d) sum_exp += std::exp(in_row[d] - max_v);
        float log_sum = max_v + std::log(sum_exp + 1e-12f);
        for (int d = 0; d < D; ++d) out_row[d] = in_row[d] - log_sum;
    }
    return out;
}

Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps) {
    Tensor out(x.shape);
    int D = x.shape.back();
    int M = static_cast<int>(x.numel() / D);
    #pragma omp parallel for schedule(static) if(M > 64)
    for (int m = 0; m < M; ++m) {
        const float* in_row = &x.data[m * D];
        float* out_row = &out.data[m * D];
        float sq_sum = 0.0f;
        for (int d = 0; d < D; ++d) sq_sum += in_row[d] * in_row[d];
        float inv_rms = 1.0f / std::sqrt(sq_sum / static_cast<float>(D) + eps);
        for (int d = 0; d < D; ++d) {
            out_row[d] = in_row[d] * inv_rms * weight.data[d];
        }
    }
    return out;
}

Tensor l2_normalize_rows(const Tensor& x, float eps) {
    assert(x.ndim() == 2);
    Tensor out(x.shape);
    int R = x.shape[0], C = x.shape[1];
    #pragma omp parallel for schedule(static) if(R > 64)
    for (int r = 0; r < R; ++r) {
        const float* in_row = &x.data[r * C];
        float* out_row = &out.data[r * C];
        float sq = 0.0f;
        for (int c = 0; c < C; ++c) sq += in_row[c] * in_row[c];
        float inv_norm = 1.0f / std::max(std::sqrt(sq), eps);
        for (int c = 0; c < C; ++c) out_row[c] = in_row[c] * inv_norm;
    }
    return out;
}

Tensor causal_scaled_dot_product_attention(const Tensor& Q, const Tensor& K, const Tensor& V) {
    // Q: [B, H, S, D], K: [B, H, KV_S, D], V: [B, H, KV_S, D]
    int B = Q.shape[0], H = Q.shape[1], S = Q.shape[2], D = Q.shape[3];
    int KV_S = K.shape[2];
    float scale = 1.0f / std::sqrt(static_cast<float>(D));
    Tensor out({B, H, S, D}, 0.0f);

    #pragma omp parallel for collapse(3) schedule(static) if(B * H * S > 32)
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            for (int s = 0; s < S; ++s) {
                const float* q_ptr = &Q.data[((b * H + h) * S + s) * D];
                const float* k_base = &K.data[((b * H + h) * KV_S) * D];
                const float* v_base = &V.data[((b * H + h) * KV_S) * D];
                float* out_ptr = &out.data[((b * H + h) * S + s) * D];

                int max_k = std::min(KV_S - 1, (KV_S - S) + s);
                std::vector<float> scores(max_k + 1);
                float max_score = -std::numeric_limits<float>::infinity();

                for (int k = 0; k <= max_k; ++k) {
                    const float* k_ptr = k_base + k * D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += q_ptr[d] * k_ptr[d];
                    float sc = dot * scale;
                    scores[k] = sc;
                    max_score = std::max(max_score, sc);
                }

                float sum_exp = 0.0f;
                for (int k = 0; k <= max_k; ++k) {
                    scores[k] = std::exp(scores[k] - max_score);
                    sum_exp += scores[k];
                }
                float inv = 1.0f / (sum_exp + 1e-12f);
                for (int k = 0; k <= max_k; ++k) {
                    float w = scores[k] * inv;
                    const float* v_ptr = v_base + k * D;
                    for (int d = 0; d < D; ++d) {
                        out_ptr[d] += w * v_ptr[d];
                    }
                }
            }
        }
    }
    return out;
}

Tensor transpose_12_4d(const Tensor& x) {
    int B = x.shape[0], A = x.shape[1], C = x.shape[2], D = x.shape[3];
    Tensor out({B, C, A, D});
    for (int b = 0; b < B; ++b) {
        for (int a = 0; a < A; ++a) {
            for (int c = 0; c < C; ++c) {
                const float* src = &x.data[((b * A + a) * C + c) * D];
                float* dst = &out.data[((b * C + c) * A + a) * D];
                std::copy(src, src + D, dst);
            }
        }
    }
    return out;
}

Tensor concat_seq_3d(const Tensor& a, const Tensor& b) {
    int B = a.shape[0], S1 = a.shape[1], S2 = b.shape[1], D = a.shape[2];
    Tensor out({B, S1 + S2, D});
    for (int batch = 0; batch < B; ++batch) {
        const float* src1 = &a.data[batch * S1 * D];
        const float* src2 = &b.data[batch * S2 * D];
        float* dst = &out.data[batch * (S1 + S2) * D];
        std::copy(src1, src1 + S1 * D, dst);
        std::copy(src2, src2 + S2 * D, dst + S1 * D);
    }
    return out;
}

Tensor slice_seq_tail_4d(const Tensor& x, int tail_len) {
    int B = x.shape[0], H = x.shape[1], S = x.shape[2], D = x.shape[3];
    int start = S - tail_len;
    Tensor out({B, H, tail_len, D});
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            const float* src = &x.data[((b * H + h) * S + start) * D];
            float* dst = &out.data[((b * H + h) * tail_len) * D];
            std::copy(src, src + tail_len * D, dst);
        }
    }
    return out;
}

Tensor ids_to_one_hot(const std::vector<int>& ids, int B, int S, int vocab_size) {
    Tensor out({B, S, vocab_size}, 0.0f);
    for (int i = 0; i < B * S; ++i) {
        int id = std::clamp(ids[i], 0, vocab_size - 1);
        out.data[i * vocab_size + id] = 1.0f;
    }
    return out;
}

float cross_entropy_loss(const Tensor& logits, const std::vector<int>& targets, int ignore_index) {
    int V = logits.shape.back();
    int M = static_cast<int>(logits.numel() / V);
    Tensor log_probs = log_softmax_last(logits);
    double loss_sum = 0.0;
    int valid_count = 0;
    for (int m = 0; m < M; ++m) {
        int t = targets[m];
        if (t == ignore_index) continue;
        t = std::clamp(t, 0, V - 1);
        loss_sum -= static_cast<double>(log_probs.data[m * V + t]);
        ++valid_count;
    }
    return valid_count > 0 ? static_cast<float>(loss_sum / valid_count) : 0.0f;
}

float kl_divergence_batchmean(const Tensor& mu, const Tensor& target) {
    Tensor lp = log_softmax_last(mu);
    int B = mu.shape[0];
    double kl = 0.0;
    const size_t n = mu.data.size();
    for (size_t i = 0; i < n; ++i) {
        float t = target.data[i];
        if (t > 1e-12f) {
            kl += static_cast<double>(t) * (std::log(static_cast<double>(t)) - static_cast<double>(lp.data[i]));
        }
    }
    float res = B > 0 ? static_cast<float>(kl / B) : 0.0f;
    return std::clamp(res, 0.0f, 100.0f);
}

} // namespace fet

