#include "fet/fe_layer.hpp"

#include <algorithm>

namespace fet {

FELayer::FELayer(
    int T_,
    float lr_,
    bool update_bias_,
    std::string energy_fn_name_,
    int num_heads_,
    int n_embed_
)
    : T(T_),
      local_lr(lr_),
      update_bias(update_bias_),
      energy_fn_name(std::move(energy_fn_name_)),
      num_heads(num_heads_),
      n_embed(n_embed_) {}

void FELayer::register_lateral(const std::string& layer_type, int size, std::mt19937& rng) {
    if (lateral_couplings.find(layer_type) == lateral_couplings.end()) {
        lateral_couplings.emplace(layer_type, LateralCoupling(size, local_lr, rng));
    }
}

void FELayer::init_embed(
    const EmbeddingParams& params,
    const std::vector<int>& input_ids,
    const std::vector<int>& position_ids,
    int B,
    int S
) {
    int vocab_size = params.word_weight.shape[0];
    int max_pos = params.pos_weight.shape[0];
    int D = params.word_weight.shape[1];

    Tensor x_word({B, S, D});
    Tensor x_pos({B, S, D});
    for (int i = 0; i < B * S; ++i) {
        int wid = std::clamp(input_ids[i], 0, vocab_size - 1);
        int pid = std::clamp(position_ids[i], 0, max_pos - 1);
        std::copy(&params.word_weight.data[wid * D], &params.word_weight.data[wid * D + D], &x_word.data[i * D]);
        std::copy(&params.pos_weight.data[pid * D], &params.pos_weight.data[pid * D + D], &x_pos.data[i * D]);
    }
    embed_x_cache_ = {std::move(x_word), std::move(x_pos)};
}

void FELayer::init_attn(int B, int S, int in_dim, int out_dim, std::mt19937& rng) {
    x_cache_["attn"] = Tensor::randn({B, S, out_dim}, rng);
    register_lateral("attn", in_dim, rng);
}

void FELayer::init_linear(int B, int S, const std::string& layer_type, int in_dim, std::mt19937& rng) {
    x_cache_[layer_type] = Tensor::randn({B, S, in_dim}, rng);
    register_lateral(layer_type, in_dim, rng);
}

std::pair<Tensor, Tensor> FELayer::forward_embed(
    const Tensor& target_activity,
    int t,
    bool requires_update,
    EmbeddingParams& params,
    const std::vector<int>& input_ids,
    const std::vector<int>& position_ids,
    int B,
    int S,
    const RMSNormParams* layer_norm
) {
    auto res = step_embed(t, T, target_activity, params, input_ids, position_ids, B, S, local_lr, requires_update, layer_norm);
    embed_x_cache_ = {res.mu_word, res.mu_pos};
    mu_cache_["embed"] = res.mu;
    error_cache_["embed"] = res.bu_err;

    Tensor err = target_activity - res.mu;
    auto [e, rec] = finalize_inference_step(res.mu, target_activity, err, t, "embed", energy_fn_name);
    energy_ += e;
    errors_.push_back(std::move(rec));
    return {res.mu_word, res.mu_pos};
}

std::pair<Tensor, Tensor> FELayer::forward_attn(
    const Tensor& target_activity,
    int t,
    bool requires_update,
    const Tensor* td_err,
    LinearParams& q_proj,
    LinearParams& k_proj,
    LinearParams& v_proj,
    const RMSNormParams* layer_norm,
    const std::optional<std::pair<Tensor, Tensor>>& kv_cache,
    bool use_cache
) {
    LateralCoupling* lc = lateral_couplings.count("attn") ? &lateral_couplings["attn"] : nullptr;
    auto res = step_attention(
        t, T, target_activity, x_cache_["attn"], lc,
        q_proj, k_proj, v_proj,
        local_lr, clamp_value, update_bias, requires_update,
        num_heads, n_embed, td_err, layer_norm, kv_cache, use_cache
    );
    if (use_cache) {
        last_kv_cache = res.kv_cache;
    }
    mu_cache_["attn"] = res.mu;
    error_cache_["attn"] = res.bu_err;
    Tensor err = target_activity - res.mu;
    auto [e, rec] = finalize_inference_step(res.mu, target_activity, err, t, "attn", energy_fn_name);
    energy_ += e;
    errors_.push_back(std::move(rec));
    x_cache_["attn"] = res.x;
    return {res.x, res.mu};
}

std::pair<Tensor, Tensor> FELayer::forward_linear(
    const Tensor& target_activity,
    const std::string& layer_type,
    int t,
    bool requires_update,
    const Tensor* td_err,
    LinearParams& layer,
    const RMSNormParams* layer_norm
) {
    LateralCoupling* lc = lateral_couplings.count(layer_type) ? &lateral_couplings[layer_type] : nullptr;
    auto res = step_linear(
        t, T, target_activity, x_cache_[layer_type], layer, lc,
        layer_type, local_lr, clamp_value, update_bias, requires_update,
        td_err, layer_norm
    );
    mu_cache_[layer_type] = res.mu;
    error_cache_[layer_type] = res.bu_err;
    Tensor err = target_activity - res.mu;
    auto [e, rec] = finalize_inference_step(res.mu, target_activity, err, t, layer_type, energy_fn_name);
    energy_ += e;
    errors_.push_back(std::move(rec));
    x_cache_[layer_type] = res.x;
    return {res.x, res.mu};
}

const Tensor* FELayer::get_x(const std::string& layer_type) const {
    auto it = x_cache_.find(layer_type);
    return it != x_cache_.end() ? &it->second : nullptr;
}

const Tensor* FELayer::get_mu(const std::string& layer_type) const {
    auto it = mu_cache_.find(layer_type);
    return it != mu_cache_.end() ? &it->second : nullptr;
}

const Tensor* FELayer::get_td_err(const std::string& layer_type) const {
    auto it = error_cache_.find(layer_type);
    return it != error_cache_.end() ? &it->second : nullptr;
}

void FELayer::clear_energy() {
    energy_ = 0.0f;
    x_cache_.clear();
    mu_cache_.clear();
    error_cache_.clear();
}

void FELayer::set_learning_rate(float lr) {
    local_lr = lr;
    for (auto& [_, lc] : lateral_couplings) {
        lc.set_learning_rate(lr);
    }
}

void FELayer::save(std::ofstream& os) const {
    os.write(reinterpret_cast<const char*>(&T), sizeof(T));
    os.write(reinterpret_cast<const char*>(&local_lr), sizeof(local_lr));
    os.write(reinterpret_cast<const char*>(&update_bias), sizeof(update_bias));
    os.write(reinterpret_cast<const char*>(&clamp_value), sizeof(clamp_value));
    os.write(reinterpret_cast<const char*>(&num_heads), sizeof(num_heads));
    os.write(reinterpret_cast<const char*>(&n_embed), sizeof(n_embed));

    uint32_t fn_len = static_cast<uint32_t>(energy_fn_name.size());
    os.write(reinterpret_cast<const char*>(&fn_len), sizeof(fn_len));
    os.write(energy_fn_name.data(), fn_len);

    uint32_t lc_count = static_cast<uint32_t>(lateral_couplings.size());
    os.write(reinterpret_cast<const char*>(&lc_count), sizeof(lc_count));
    for (const auto& [key, lc] : lateral_couplings) {
        uint32_t klen = static_cast<uint32_t>(key.size());
        os.write(reinterpret_cast<const char*>(&klen), sizeof(klen));
        os.write(key.data(), klen);
        lc.save(os);
    }
}

FELayer FELayer::load(std::ifstream& is) {
    FELayer layer;
    is.read(reinterpret_cast<char*>(&layer.T), sizeof(layer.T));
    is.read(reinterpret_cast<char*>(&layer.local_lr), sizeof(layer.local_lr));
    is.read(reinterpret_cast<char*>(&layer.update_bias), sizeof(layer.update_bias));
    is.read(reinterpret_cast<char*>(&layer.clamp_value), sizeof(layer.clamp_value));
    is.read(reinterpret_cast<char*>(&layer.num_heads), sizeof(layer.num_heads));
    is.read(reinterpret_cast<char*>(&layer.n_embed), sizeof(layer.n_embed));

    uint32_t fn_len = 0;
    is.read(reinterpret_cast<char*>(&fn_len), sizeof(fn_len));
    layer.energy_fn_name.resize(fn_len);
    is.read(layer.energy_fn_name.data(), fn_len);

    uint32_t lc_count = 0;
    is.read(reinterpret_cast<char*>(&lc_count), sizeof(lc_count));
    for (uint32_t i = 0; i < lc_count; ++i) {
        uint32_t klen = 0;
        is.read(reinterpret_cast<char*>(&klen), sizeof(klen));
        std::string key(klen, '\0');
        is.read(key.data(), klen);
        layer.lateral_couplings.emplace(std::move(key), LateralCoupling::load(is));
    }
    return layer;
}

} // namespace fet

