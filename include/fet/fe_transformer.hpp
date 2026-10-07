#pragma once

#include "fet/config.hpp"
#include "fet/layers.hpp"
#include <random>
#include <string>
#include <vector>

namespace fet {

class FETransformer {
private:
    std::mt19937 rng_;

public:
    FEConfig config;
    EmbeddingModule embedding;
    std::vector<TransformerStage> blocks;
    ProjectionHead output;

    explicit FETransformer(const FEConfig& cfg);

    void set_learning_rate(float lr);
    void clear_kv_caches();

    // Forward pass with iterative variational free-energy minimization over T steps.
    // Returns logits of shape [B, S, vocab_size].
    Tensor forward(
        const std::vector<int>& target_ids,
        const std::vector<int>& input_ids,
        int B,
        int S,
        bool requires_update = true,
        bool use_kv_cache = false
    );

    // Compute aggregated free energy for the most recent forward pass.
    float compute_batch_energy() const;

    void save_checkpoint(const std::string& path) const;
    static FETransformer load_checkpoint(const std::string& path, const FEConfig& cfg);
};

} // namespace fet
