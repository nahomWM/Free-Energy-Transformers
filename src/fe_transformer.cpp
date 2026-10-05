#include "fet/fe_transformer.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace fet {

FEConfig load_best_config(const std::string& path) {
    FEConfig cfg;
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return cfg;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = line.substr(0, colon);
        std::string val = line.substr(colon + 1);
        // trim
        auto ltrim = [](std::string& s) {
            s.erase(0, s.find_first_not_of(" \t\r\n"));
        };
        auto rtrim = [](std::string& s) {
            auto p = s.find_last_not_of(" \t\r\n\"'");
            if (p != std::string::npos) s.erase(p + 1);
            else s.clear();
        };
        ltrim(key); rtrim(key);
        ltrim(val); rtrim(val);
        if (!val.empty() && (val.front() == '"' || val.front() == '\'')) val.erase(0, 1);

        try {
            if (key == "vocab_size") cfg.vocab_size = std::stoi(val);
            else if (key == "block_size") cfg.block_size = std::stoi(val);
            else if (key == "lr") cfg.local_lr = std::stof(val);
            else if (key == "peak_learning_rate") cfg.peak_lr = std::stof(val);
            else if (key == "warmup_steps") cfg.warmup_steps = std::stoi(val);
            else if (key == "n_embed") cfg.n_embed = std::stoi(val);
            else if (key == "dropout") cfg.dropout = std::stof(val);
            else if (key == "T") cfg.inference_steps = std::stoi(val);
            else if (key == "update_bias") cfg.update_bias = (val == "true" || val == "True" || val == "1");
            else if (key == "num_heads") cfg.num_heads = std::stoi(val);
            else if (key == "n_blocks") cfg.n_blocks = std::stoi(val);
            else if (key == "batch_size") cfg.batch_size = std::stoi(val);
            else if (key == "num_epochs") cfg.num_epochs = std::stoi(val);
            else if (key == "internal_energy_fn_name") cfg.internal_energy_fn = val;
            else if (key == "output_energy_fn_name") cfg.output_energy_fn = val;
            else if (key == "combined_internal_weight") cfg.combined_internal_weight = std::stof(val);
            else if (key == "combined_output_weight") cfg.combined_output_weight = std::stof(val);
            else if (key == "alpha") cfg.alpha = std::stof(val);
        } catch (...) {
            // ignore malformed lines
        }
    }
    return cfg;
}

FETransformer::FETransformer(const FEConfig& cfg)
    : rng_(cfg.seed),
      config(cfg),
      embedding(cfg, rng_),
      output(cfg, rng_) {
    blocks.reserve(cfg.n_blocks);
    for (int i = 0; i < cfg.n_blocks; ++i) {
        blocks.emplace_back(cfg, rng_);
    }
}

void FETransformer::set_learning_rate(float lr) {
    embedding.fe_layer.set_learning_rate(lr);
    for (auto& b : blocks) {
        b.attn.fe_qkv.set_learning_rate(lr);
        b.attn.fe_output.set_learning_rate(lr);
        b.mlp.fe_layer1.set_learning_rate(lr);
        b.mlp.fe_layer2.set_learning_rate(lr);
    }
    output.fe_layer.set_learning_rate(lr);
}

void FETransformer::clear_kv_caches() {
    for (auto& b : blocks) {
        b.attn.clear_kv_cache();
    }
}

Tensor FETransformer::forward(
    const std::vector<int>& target_ids,
    const std::vector<int>& input_ids,
    int B,
    int S,
    bool requires_update,
    bool use_kv_cache
) {
    // Clear previous energies and errors
    embedding.fe_layer.clear_energy();
    embedding.fe_layer.clear_errors();
    for (auto& b : blocks) {
        b.attn.fe_qkv.clear_energy();
        b.attn.fe_qkv.clear_errors();
        b.attn.fe_output.clear_energy();
        b.attn.fe_output.clear_errors();
        b.mlp.fe_layer1.clear_energy();
        b.mlp.fe_layer1.clear_errors();
        b.mlp.fe_layer2.clear_energy();
        b.mlp.fe_layer2.clear_errors();
    }
    output.fe_layer.clear_energy();
    output.fe_layer.clear_errors();

    std::vector<int> clamped_in = input_ids;
    std::vector<int> clamped_tgt = target_ids;
    for (int& v : clamped_in) v = std::clamp(v, 0, config.vocab_size - 1);
    for (int& v : clamped_tgt) v = std::clamp(v, 0, config.vocab_size - 1);

    Tensor target_logits = ids_to_one_hot(clamped_tgt, B, S, config.vocab_size);
    std::vector<int> position_ids(B * S);
    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < S; ++s) {
            position_ids[b * S + s] = s;
        }
    }

    // Initialize all Free-Energy layers
    embedding.fe_layer.init_embed(embedding.params, clamped_in, position_ids, B, S);
    for (auto& b : blocks) {
        b.attn.fe_qkv.init_attn(B, S, config.n_embed, config.n_embed, rng_);
        b.attn.fe_output.init_linear(B, S, "linear_attn", config.n_embed, rng_);
        b.mlp.fe_layer1.init_linear(B, S, "fc1", config.n_embed, rng_);
        b.mlp.fe_layer2.init_linear(B, S, "fc2", 4 * config.n_embed, rng_);
    }
    output.fe_layer.init_linear(B, S, "linear_output", config.n_embed, rng_);

    // Iterative variational free-energy minimization
    for (int t = 0; t < config.inference_steps; ++t) {
        // Output layer
        const Tensor* td_mlp2 = (t > 0 && !blocks.empty()) ? blocks.back().mlp.fe_layer2.get_td_err("fc2") : nullptr;
        output.fe_layer.forward_linear(
            target_logits, "linear_output", t, requires_update,
            td_mlp2, output.output, nullptr
        );

        // Transformer blocks in reverse order
        for (int idx = static_cast<int>(blocks.size()) - 1; idx >= 0; --idx) {
            auto& block = blocks[idx];
            const Tensor* next_target = (idx < static_cast<int>(blocks.size()) - 1)
                ? blocks[idx + 1].attn.fe_qkv.get_x("attn")
                : output.fe_layer.get_x("linear_output");

