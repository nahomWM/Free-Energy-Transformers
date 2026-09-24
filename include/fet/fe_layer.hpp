#pragma once

#include "fet/fe_dynamics.hpp"
#include "fet/lateral_coupling.hpp"
#include "fet/tensor.hpp"
#include <map>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace fet {

// Free-Energy Layer managing iterative variational state inference and local plasticity.
class FELayer {
public:
    int T = 2;
    float local_lr = 1e-3f;
    bool update_bias = false;
    float clamp_value = 3.0f;
    std::string energy_fn_name = "fe_quad";
    int num_heads = 0;
    int n_embed = 0;

    std::map<std::string, LateralCoupling> lateral_couplings;
    std::optional<std::pair<Tensor, Tensor>> last_kv_cache;

    FELayer() = default;
    FELayer(
        int T,
        float lr,
        bool update_bias,
        std::string energy_fn_name,
        int num_heads = 0,
        int n_embed = 0
    );

    void register_lateral(const std::string& layer_type, int size, std::mt19937& rng);

    void init_embed(
        const EmbeddingParams& params,
        const std::vector<int>& input_ids,
        const std::vector<int>& position_ids,
        int B,
        int S
    );

    void init_attn(int B, int S, int in_dim, int out_dim, std::mt19937& rng);
    void init_linear(int B, int S, const std::string& layer_type, int in_dim, std::mt19937& rng);

    std::pair<Tensor, Tensor> forward_embed(
        const Tensor& target_activity,
        int t,
        bool requires_update,
        EmbeddingParams& params,
        const std::vector<int>& input_ids,
        const std::vector<int>& position_ids,
        int B,
        int S,
        const RMSNormParams* layer_norm = nullptr
    );

    std::pair<Tensor, Tensor> forward_attn(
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
    );

    std::pair<Tensor, Tensor> forward_linear(
        const Tensor& target_activity,
        const std::string& layer_type,
        int t,
        bool requires_update,
        const Tensor* td_err,
        LinearParams& layer,
        const RMSNormParams* layer_norm = nullptr
    );

    const Tensor* get_x(const std::string& layer_type) const;
    const Tensor* get_mu(const std::string& layer_type) const;
    const Tensor* get_td_err(const std::string& layer_type) const;

    float get_energy() const { return energy_; }
    void clear_energy();
    const std::vector<StepErrorRecord>& get_errors() const { return errors_; }
    void clear_errors() { errors_.clear(); }

    void set_learning_rate(float lr);
    float get_learning_rate() const { return local_lr; }

    void save(std::ofstream& os) const;
    static FELayer load(std::ifstream& is);

private:
    std::map<std::string, Tensor> x_cache_;
    std::map<std::string, Tensor> mu_cache_;
    std::map<std::string, Tensor> error_cache_;
    std::pair<Tensor, Tensor> embed_x_cache_;
    float energy_ = 0.0f;
    std::vector<StepErrorRecord> errors_;
};

} // namespace fet

