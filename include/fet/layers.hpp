#pragma once

#include "fet/config.hpp"
#include "fet/fe_dynamics.hpp"
#include "fet/fe_layer.hpp"
#include <fstream>
#include <optional>
#include <random>
#include <utility>

namespace fet {

class EmbeddingModule {
public:
    EmbeddingParams params;
    RMSNormParams rms_norm;
    FELayer fe_layer;

    EmbeddingModule() = default;
    EmbeddingModule(const FEConfig& cfg, std::mt19937& rng);

    void save(std::ofstream& os) const;
    static EmbeddingModule load(std::ifstream& is);
};

class AttentionModule {
public:
    int num_heads = 0;
    int n_embed = 0;
    int head_dim = 0;

    LinearParams q;
    LinearParams k;
    LinearParams v;
    LinearParams output;

    FELayer fe_qkv;
    FELayer fe_output;

    std::optional<std::pair<Tensor, Tensor>> kv_cache;

    AttentionModule() = default;
    AttentionModule(const FEConfig& cfg, std::mt19937& rng);

    void clear_kv_cache() { kv_cache.reset(); }
    void save(std::ofstream& os) const;
    static AttentionModule load(std::ifstream& is);
};

class FeedForwardModule {
public:
    LinearParams fc1;
    LinearParams fc2;
    FELayer fe_layer1;
    FELayer fe_layer2;

    FeedForwardModule() = default;
    FeedForwardModule(const FEConfig& cfg, std::mt19937& rng);

    void save(std::ofstream& os) const;
    static FeedForwardModule load(std::ifstream& is);
};

class TransformerStage {
public:
    RMSNormParams ln1;
    AttentionModule attn;
    RMSNormParams ln2;
    FeedForwardModule mlp;

    TransformerStage() = default;
    TransformerStage(const FEConfig& cfg, std::mt19937& rng);

    void save(std::ofstream& os) const;
    static TransformerStage load(std::ifstream& is);
};

class ProjectionHead {
public:
    LinearParams output;
    FELayer fe_layer;

    ProjectionHead() = default;
    ProjectionHead(const FEConfig& cfg, std::mt19937& rng);

    void save(std::ofstream& os) const;
    static ProjectionHead load(std::ifstream& is);
};

} // namespace fet

