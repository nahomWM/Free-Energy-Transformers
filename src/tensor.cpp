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
