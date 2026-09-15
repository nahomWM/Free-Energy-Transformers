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
