#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <random>
#include <string>
#include <vector>

namespace fet {

class Tensor {
public:
    std::vector<int> shape;
    std::vector<float> data;

    Tensor() = default;
    explicit Tensor(std::vector<int> shape, float fill = 0.0f);

    static Tensor zeros(std::vector<int> shape);
    static Tensor ones(std::vector<int> shape);
    static Tensor randn(std::vector<int> shape, std::mt19937& rng, float mean = 0.0f, float std = 1.0f);
    static Tensor xavier_uniform(std::vector<int> shape, std::mt19937& rng);

    size_t numel() const;
    int ndim() const { return static_cast<int>(shape.size()); }
    int size(int dim) const;

    Tensor view(std::vector<int> new_shape) const;
    Tensor clone() const { return *this; }

    float& at(int i) { return data[i]; }
    const float& at(int i) const { return data[i]; }
    float& at(int i, int j) { return data[i * shape[1] + j]; }
    const float& at(int i, int j) const { return data[i * shape[1] + j]; }
    float& at(int b, int s, int d) { return data[(b * shape[1] + s) * shape[2] + d]; }
    const float& at(int b, int s, int d) const { return data[(b * shape[1] + s) * shape[2] + d]; }

    // Element-wise operations
    Tensor operator+(const Tensor& other) const;
    Tensor operator-(const Tensor& other) const;
    Tensor operator*(float scalar) const;
    Tensor& add_scaled_(const Tensor& other, float scale);
    Tensor& clamp_(float min_val, float max_val);
    Tensor clamped(float min_val, float max_val) const;

    float mean() const;
    float sum() const;

    void save(std::ofstream& os) const;
    static Tensor load(std::ifstream& is);
};

// Linear algebra & neural network primitives
Tensor matmul_2d(const Tensor& A, const Tensor& B);          // [M, K] x [K, N] -> [M, N]
Tensor matmul_2d_trans_b(const Tensor& A, const Tensor& B);  // [M, K] x [N, K] -> [M, N]
Tensor matmul_3d_2d(const Tensor& A, const Tensor& W);       // [B, S, I] x [O, I]^T -> [B, S, O]
Tensor matmul_3d_2d_no_trans(const Tensor& A, const Tensor& W); // [B, S, O] x [O, I] -> [B, S, I]
Tensor linear_forward(const Tensor& x, const Tensor& W, const Tensor& b, bool has_bias);

Tensor gelu(const Tensor& x);
Tensor softmax_last(const Tensor& x);
Tensor log_softmax_last(const Tensor& x);
Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps = 1e-6f);
Tensor l2_normalize_rows(const Tensor& x, float eps = 1e-12f);

// Attention & Losses
Tensor causal_scaled_dot_product_attention(
    const Tensor& Q, // [B, H, S, D]
    const Tensor& K, // [B, H, KV_S, D]
    const Tensor& V  // [B, H, KV_S, D]
);

Tensor transpose_12_4d(const Tensor& x); // [B, A, C, D] -> [B, C, A, D]
Tensor concat_seq_3d(const Tensor& a, const Tensor& b); // [B, S1, D] + [B, S2, D] -> [B, S1+S2, D]
Tensor slice_seq_tail_4d(const Tensor& x, int tail_len); // [B, H, S, D] -> [B, H, tail_len, D]

Tensor ids_to_one_hot(const std::vector<int>& ids, int B, int S, int vocab_size);
float cross_entropy_loss(const Tensor& logits, const std::vector<int>& targets, int ignore_index = 0);
float kl_divergence_batchmean(const Tensor& mu, const Tensor& target);

} // namespace fet

