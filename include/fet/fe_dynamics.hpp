#pragma once

#include "fet/lateral_coupling.hpp"
#include "fet/tensor.hpp"
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace fet {

struct LinearParams {
    Tensor weight; // [out_dim, in_dim]
    Tensor bias;   // [out_dim]
    bool has_bias = true;

    LinearParams() = default;
    LinearParams(int in_dim, int out_dim, std::mt19937& rng, bool bias_enabled = true);
    Tensor forward(const Tensor& x) const;
    void save(std::ofstream& os) const;
    static LinearParams load(std::ifstream& is);
};

struct EmbeddingParams {
    Tensor word_weight; // [vocab_size, n_embed]
    Tensor pos_weight;  // [block_size, n_embed]

    EmbeddingParams() = default;
    EmbeddingParams(int vocab_size, int block_size, int n_embed, std::mt19937& rng);
    void save(std::ofstream& os) const;
    static EmbeddingParams load(std::ifstream& is);
};

struct RMSNormParams {
    Tensor weight; // [n_embed]

    RMSNormParams() = default;
    explicit RMSNormParams(int n_embed);
    Tensor forward(const Tensor& x) const;
    void save(std::ofstream& os) const;
    static RMSNormParams load(std::ifstream& is);
};

struct StepErrorRecord {
    int step = 0;
    std::string layer_type;
    float error_mean = 0.0f;
};

struct EmbedStepResult {
    Tensor mu;
    Tensor mu_word;
    Tensor mu_pos;
    Tensor bu_err;
};

struct LinearStepResult {
    Tensor x;
    Tensor mu;
    Tensor bu_err;
};

struct AttnStepResult {
    Tensor x;
    Tensor mu;
    Tensor bu_err;
    std::optional<std::pair<Tensor, Tensor>> kv_cache;
};

float compute_free_energy(const Tensor& mu, const Tensor& target, const std::string& energy_fn_name);

std::pair<float, StepErrorRecord> finalize_inference_step(
    const Tensor& mu,
    const Tensor& target,
    const Tensor& error,
    int t,
    const std::string& layer_type,
    const std::string& energy_fn_name
);

EmbedStepResult step_embed(
    int t,
    int T,
    const Tensor& target,
    EmbeddingParams& params,
    const std::vector<int>& input_ids,
    const std::vector<int>& position_ids,
    int B,
    int S,
    float local_lr,
    bool requires_update,
    const RMSNormParams* layer_norm = nullptr
);

LinearStepResult step_linear(
    int t,
    int T,
    const Tensor& target,
    Tensor x,
    LinearParams& layer,
    LateralCoupling* lateral_conn,
    const std::string& layer_type,
    float local_lr,
    float clamp_value,
    bool update_bias,
    bool requires_update,
    const Tensor* td_err,
    const RMSNormParams* layer_norm = nullptr
);

AttnStepResult step_attention(
    int t,
    int T,
    const Tensor& target,
    Tensor x,
    LateralCoupling* lateral_conn,
    LinearParams& q_proj,
    LinearParams& k_proj,
    LinearParams& v_proj,
    float local_lr,
    float clamp_value,
    bool update_bias,
    bool requires_update,
    int num_heads,
    int n_embed,
    const Tensor* td_err,
    const RMSNormParams* layer_norm,
    const std::optional<std::pair<Tensor, Tensor>>& kv_cache,
    bool use_cache
);

} // namespace fet

