#include "fet/fe_dynamics.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace fet {

LinearParams::LinearParams(int in_dim, int out_dim, std::mt19937& rng, bool bias_enabled)
    : has_bias(bias_enabled) {
    // Kaiming/Xavier-like uniform initialization matching PyTorch nn.Linear
    float bound = 1.0f / std::sqrt(static_cast<float>(in_dim));
    weight = Tensor({out_dim, in_dim});
    std::uniform_real_distribution<float> dist(-bound, bound);
    for (float& v : weight.data) v = dist(rng);
    bias = Tensor({out_dim}, 0.0f);
    if (has_bias) {
        for (float& v : bias.data) v = dist(rng);
    }
}

Tensor LinearParams::forward(const Tensor& x) const {
    return linear_forward(x, weight, bias, has_bias);
}

void LinearParams::save(std::ofstream& os) const {
    os.write(reinterpret_cast<const char*>(&has_bias), sizeof(has_bias));
    weight.save(os);
    bias.save(os);
}

LinearParams LinearParams::load(std::ifstream& is) {
    LinearParams p;
    is.read(reinterpret_cast<char*>(&p.has_bias), sizeof(p.has_bias));
    p.weight = Tensor::load(is);
    p.bias = Tensor::load(is);
    return p;
}

EmbeddingParams::EmbeddingParams(int vocab_size, int block_size, int n_embed, std::mt19937& rng) {
    word_weight = Tensor::randn({vocab_size, n_embed}, rng, 0.0f, 1.0f);
    pos_weight = Tensor::randn({block_size, n_embed}, rng, 0.0f, 1.0f);
}

void EmbeddingParams::save(std::ofstream& os) const {
    word_weight.save(os);
    pos_weight.save(os);
}

EmbeddingParams EmbeddingParams::load(std::ifstream& is) {
    EmbeddingParams p;
    p.word_weight = Tensor::load(is);
    p.pos_weight = Tensor::load(is);
    return p;
}

RMSNormParams::RMSNormParams(int n_embed) {
    weight = Tensor::ones({n_embed});
}

Tensor RMSNormParams::forward(const Tensor& x) const {
    return rms_norm(x, weight);
}

void RMSNormParams::save(std::ofstream& os) const {
    weight.save(os);
}

RMSNormParams RMSNormParams::load(std::ifstream& is) {
    RMSNormParams p;
    p.weight = Tensor::load(is);
    return p;
}

float compute_free_energy(const Tensor& mu, const Tensor& target, const std::string& energy_fn_name) {
    if (energy_fn_name == "fe_quad" || energy_fn_name == "pc_e") {
        double sum = 0.0;
        const size_t n = mu.data.size();
        #pragma omp parallel for reduction(+:sum) schedule(static) if(n > 4096)
        for (size_t i = 0; i < n; ++i) {
            float diff = mu.data[i] - target.data[i];
            sum += 0.5 * static_cast<double>(diff * diff);
        }
        return n > 0 ? static_cast<float>(sum / static_cast<double>(n)) : 0.0f;
    } else if (energy_fn_name == "kld") {
        return kl_divergence_batchmean(mu, target);
    }
    throw std::invalid_argument("Unknown free energy function: " + energy_fn_name);
}

std::pair<float, StepErrorRecord> finalize_inference_step(
    const Tensor& mu,
    const Tensor& target,
    const Tensor& error,
    int t,
    const std::string& layer_type,
    const std::string& energy_fn_name
) {
    float energy = compute_free_energy(mu, target, energy_fn_name);
    StepErrorRecord rec{t, layer_type, error.mean()};
    return {energy, rec};
}

EmbedStepResult step_embed(
    int /*t*/,
    int /*T*/,
    const Tensor& target,
    EmbeddingParams& params,
    const std::vector<int>& input_ids,
    const std::vector<int>& position_ids,
    int B,
    int S,
    float local_lr,
    bool requires_update,
    const RMSNormParams* layer_norm
) {
    int vocab_size = params.word_weight.shape[0];
    int max_pos = params.pos_weight.shape[0];
    int D = params.word_weight.shape[1];

    Tensor mu_word({B, S, D});
    Tensor mu_pos({B, S, D});

    for (int i = 0; i < B * S; ++i) {
        int wid = std::clamp(input_ids[i], 0, vocab_size - 1);
        int pid = std::clamp(position_ids[i], 0, max_pos - 1);
        const float* w_row = &params.word_weight.data[wid * D];
        const float* p_row = &params.pos_weight.data[pid * D];
        std::copy(w_row, w_row + D, &mu_word.data[i * D]);
        std::copy(p_row, p_row + D, &mu_pos.data[i * D]);
    }

    Tensor mu = mu_word + mu_pos;
    Tensor mu_norm = layer_norm ? layer_norm->forward(mu) : mu;
    Tensor error = target - mu_norm;

    if (requires_update) {
        for (int i = 0; i < B * S; ++i) {
            int wid = std::clamp(input_ids[i], 0, vocab_size - 1);
            int pid = std::clamp(position_ids[i], 0, max_pos - 1);
            float* w_row = &params.word_weight.data[wid * D];
            float* p_row = &params.pos_weight.data[pid * D];
            const float* e_row = &error.data[i * D];
            for (int d = 0; d < D; ++d) {
                float delta = std::clamp(local_lr * e_row[d], -0.01f, 0.01f);
                w_row[d] += delta;
                p_row[d] += delta;
            }
        }
    }

    return {std::move(mu), std::move(mu_word), std::move(mu_pos), std::move(error)};
}

LinearStepResult step_linear(
    int /*t*/,
    int /*T*/,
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
    const RMSNormParams* layer_norm
) {
    Tensor x_input;
    if (layer_norm && layer_type == "fc1") {
        x_input = layer_norm->forward(x);
    } else if (layer_type == "fc2") {
        x_input = gelu(x);
    } else {
        x_input = x;
    }

    Tensor mu = layer.forward(x_input);

    if (layer_type == "fc1") {
        mu = gelu(mu);
    } else if (layer_norm && (layer_type == "linear_attn" || layer_type == "fc2")) {
        mu = layer_norm->forward(mu);
    }

    Tensor bu_err = (layer_type == "linear_output") ? (target - softmax_last(mu)) : (target - mu);

    // Project bottom-up error through weights: bu_err @ W -> [B, S, in_dim]
    Tensor error_proj = matmul_3d_2d_no_trans(bu_err, layer.weight);
    Tensor error = td_err ? (error_proj - *td_err) : error_proj;

    if (lateral_conn) {
        Tensor delta_x = lateral_conn->forward(x, error);
        x.add_scaled_(delta_x, local_lr);
        if (requires_update) {
            lateral_conn->update_weights(x);
        }
    } else {
        x.add_scaled_(error, local_lr);
    }

    float c = std::abs(clamp_value);
    x.clamp_(-c, c);

    if (requires_update) {
        int B = bu_err.shape[0], S = bu_err.shape[1], V = bu_err.shape[2];
        int H = x_input.shape[2];
        int M = B * S;

        // delta_W[v, h] = local_lr * sum_{b,s} bu_err[b,s,v] * x_input[b,s,h]
        #pragma omp parallel for collapse(2) schedule(static) if(V * H > 1024)
        for (int v = 0; v < V; ++v) {
            for (int h = 0; h < H; ++h) {
                float acc = 0.0f;
                for (int m = 0; m < M; ++m) {
                    acc += bu_err.data[m * V + v] * x_input.data[m * H + h];
                }
                float dw = std::clamp(local_lr * acc, -0.01f, 0.01f);
                layer.weight.data[v * H + h] += dw;
            }
        }

        if (layer.has_bias && update_bias) {
            for (int v = 0; v < V; ++v) {
                float sum_b = 0.0f;
                for (int m = 0; m < M; ++m) {
                    sum_b += bu_err.data[m * V + v];
                }
                float db = std::clamp(local_lr * (sum_b / static_cast<float>(M)), -0.01f, 0.01f);
                layer.bias.data[v] += db;
            }
        }
    }

    return {std::move(x), std::move(mu), std::move(bu_err)};
}

AttnStepResult step_attention(
    int /*t*/,
    int /*T*/,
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
) {
    Tensor x_norm = layer_norm ? layer_norm->forward(x) : x;
    int B = target.shape[0], S = target.shape[1], D = target.shape[2];
    int head_dim = n_embed / num_heads;

    Tensor Q = q_proj.forward(x_norm);
    Tensor K, V;

    if (use_cache && kv_cache.has_value()) {
        Tensor K_new = k_proj.forward(x_norm);
        Tensor V_new = v_proj.forward(x_norm);
        K = concat_seq_3d(kv_cache->first, K_new);
        V = concat_seq_3d(kv_cache->second, V_new);
    } else {
        K = k_proj.forward(x_norm);
        V = v_proj.forward(x_norm);
    }

    std::optional<std::pair<Tensor, Tensor>> new_kv_cache;
    if (use_cache) {
        new_kv_cache = std::make_pair(K, V);
    }

    int KV_S = K.shape[1];
    // Reshape to [B, S, num_heads, head_dim] -> transpose to [B, num_heads, S, head_dim]
    Tensor Q_heads = transpose_12_4d(Q.view({B, S, num_heads, head_dim}));
    Tensor K_heads = transpose_12_4d(K.view({B, KV_S, num_heads, head_dim}));
    Tensor V_heads = transpose_12_4d(V.view({B, KV_S, num_heads, head_dim}));

    Tensor mu_heads = causal_scaled_dot_product_attention(Q_heads, K_heads, V_heads);
    Tensor mu = transpose_12_4d(mu_heads).view({B, S, D});

    Tensor bu_err = target - mu;
    Tensor error = td_err ? (bu_err - *td_err) : bu_err;

    if (lateral_conn) {
        Tensor delta_x = lateral_conn->forward(x, error);
        x.add_scaled_(delta_x, local_lr);
        if (requires_update) {
            lateral_conn->update_weights(x);
        }
    } else {
        x.add_scaled_(error, local_lr);
    }

    float c = std::abs(clamp_value);
    x.clamp_(-c, c);

    if (requires_update) {
        Tensor K_upd = slice_seq_tail_4d(K_heads, S);
        Tensor V_upd = slice_seq_tail_4d(V_heads, S);
        float inv_bs = 1.0f / static_cast<float>(B * S);

        for (int h = 0; h < num_heads; ++h) {
            int start_row = h * head_dim;
            #pragma omp parallel for collapse(2) schedule(static) if(head_dim * n_embed > 1024)
            for (int d = 0; d < head_dim; ++d) {
                for (int e = 0; e < n_embed; ++e) {
                    float acc_q = 0.0f, acc_k = 0.0f, acc_v = 0.0f;
                    for (int b = 0; b < B; ++b) {
                        for (int s = 0; s < S; ++s) {
                            float xv = x_norm.data[(b * S + s) * n_embed + e];
                            size_t qkv_idx = ((b * num_heads + h) * S + s) * head_dim + d;
                            acc_q += Q_heads.data[qkv_idx] * xv;
                            acc_k += K_upd.data[qkv_idx] * xv;
                            acc_v += V_upd.data[qkv_idx] * xv;
                        }
                    }
                    int row = start_row + d;
                    q_proj.weight.data[row * n_embed + e] += std::clamp(local_lr * acc_q * inv_bs, -c, c);
                    k_proj.weight.data[row * n_embed + e] += std::clamp(local_lr * acc_k * inv_bs, -c, c);
                    v_proj.weight.data[row * n_embed + e] += std::clamp(local_lr * acc_v * inv_bs, -c, c);
                }
            }
            if (update_bias) {
                for (int d = 0; d < head_dim; ++d) {
                    float sum_q = 0.0f, sum_k = 0.0f, sum_v = 0.0f;
                    for (int b = 0; b < B; ++b) {
                        for (int s = 0; s < S; ++s) {
                            size_t qkv_idx = ((b * num_heads + h) * S + s) * head_dim + d;
                            sum_q += Q_heads.data[qkv_idx];
                            sum_k += K_upd.data[qkv_idx];
                            sum_v += V_upd.data[qkv_idx];
                        }
                    }
                    int row = start_row + d;
                    if (q_proj.has_bias) q_proj.bias.data[row] += std::clamp(local_lr * sum_q * inv_bs * inv_bs, -c, c);
                    if (k_proj.has_bias) k_proj.bias.data[row] += std::clamp(local_lr * sum_k * inv_bs * inv_bs, -c, c);
                    if (v_proj.has_bias) v_proj.bias.data[row] += std::clamp(local_lr * sum_v * inv_bs * inv_bs, -c, c);
                }
            }
        }
    }

    return {std::move(x), std::move(mu), std::move(bu_err), std::move(new_kv_cache)};
}

} // namespace fet

