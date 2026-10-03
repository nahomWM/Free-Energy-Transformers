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
