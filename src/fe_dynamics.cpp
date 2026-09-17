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
