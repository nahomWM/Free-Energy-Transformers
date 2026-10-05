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

            const RMSNormParams* ln2_ptr = (idx < static_cast<int>(blocks.size()) - 1) ? &block.ln2 : nullptr;
            const Tensor* td_mlp1 = (t > 0) ? block.mlp.fe_layer1.get_td_err("fc1") : nullptr;

            block.mlp.fe_layer2.forward_linear(
                *next_target, "fc2", t, requires_update,
                td_mlp1, block.mlp.fc2, ln2_ptr
            );

            const Tensor* td_attn_op = (t > 0) ? block.attn.fe_output.get_td_err("linear_attn") : nullptr;
            block.mlp.fe_layer1.forward_linear(
                *block.mlp.fe_layer2.get_x("fc2"), "fc1", t, requires_update,
                td_attn_op, block.mlp.fc1, &block.ln1
            );

            const Tensor* td_embed = nullptr;
            if (t > 0) {
                td_embed = (idx == 0)
                    ? embedding.fe_layer.get_td_err("embed")
                    : blocks[idx - 1].mlp.fe_layer2.get_td_err("fc2");
            }
            const Tensor* td_attn_qkv = (t > 0) ? block.attn.fe_qkv.get_td_err("attn") : nullptr;

            block.attn.fe_output.forward_linear(
                *block.mlp.fe_layer1.get_x("fc1"), "linear_attn", t, requires_update,
                td_attn_qkv, block.attn.output, &block.ln1
            );

            block.attn.fe_qkv.forward_attn(
                *block.attn.fe_output.get_x("linear_attn"), t, requires_update,
                td_embed, block.attn.q, block.attn.k, block.attn.v,
                &block.ln2, use_kv_cache ? block.attn.kv_cache : std::nullopt, use_kv_cache
            );

            if (use_kv_cache && t == config.inference_steps - 1) {
                block.attn.kv_cache = block.attn.fe_qkv.last_kv_cache;
            }
        }

        // Embedding layer
        const Tensor* embed_target = blocks.empty()
            ? output.fe_layer.get_x("linear_output")
            : blocks[0].attn.fe_qkv.get_x("attn");
        const RMSNormParams* embed_ln = blocks.empty() ? nullptr : &blocks.back().ln2;

        embedding.fe_layer.forward_embed(
            *embed_target, t, requires_update, embedding.params,
            clamped_in, position_ids, B, S, embed_ln
        );
    }

    const Tensor* logits = output.fe_layer.get_mu("linear_output");
    return *logits;
}

float FETransformer::compute_batch_energy() const {
    std::vector<float> internal_energies;
    auto collect = [&](const FELayer& fl) {
        float e = fl.get_energy();
        if (!std::isnan(e)) internal_energies.push_back(e);
    };

    collect(embedding.fe_layer);
    for (const auto& b : blocks) {
        collect(b.attn.fe_qkv);
        collect(b.attn.fe_output);
        collect(b.mlp.fe_layer1);
        collect(b.mlp.fe_layer2);
    }

    float out_e = output.fe_layer.get_energy();
    bool out_is_kld = (output.fe_layer.energy_fn_name == "kld");
    if (!out_is_kld && !std::isnan(out_e)) {
        internal_energies.push_back(out_e);
    }

    float avg_internal = internal_energies.empty()
        ? 0.0f
        : std::accumulate(internal_energies.begin(), internal_energies.end(), 0.0f) /
              static_cast<float>(internal_energies.size());

    if (out_is_kld && !std::isnan(out_e)) {
        return config.combined_internal_weight * avg_internal + config.combined_output_weight * out_e;
    }
    return avg_internal;
}

void FETransformer::save_checkpoint(const std::string& path) const {
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    std::ofstream os(path, std::ios::binary);
    if (!os.is_open()) {
        throw std::runtime_error("Failed to open checkpoint for writing: " + path);
    }
    const uint32_t magic = 0x46455431; // "FET1"
    os.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    int32_t nb = static_cast<int32_t>(blocks.size());
    os.write(reinterpret_cast<const char*>(&nb), sizeof(nb));
    embedding.save(os);
    for (const auto& b : blocks) b.save(os);
    output.save(os);
}

FETransformer FETransformer::load_checkpoint(const std::string& path, const FEConfig& cfg) {
    std::ifstream is(path, std::ios::binary);
    if (!is.is_open()) {
        throw std::runtime_error("Failed to open checkpoint for reading: " + path);
    }
    uint32_t magic = 0;
    is.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    if (magic != 0x46455431) {
        throw std::runtime_error("Invalid checkpoint magic header in: " + path);
    }
    int32_t nb = 0;
    is.read(reinterpret_cast<char*>(&nb), sizeof(nb));

    FETransformer model(cfg);
    model.embedding = EmbeddingModule::load(is);
    model.blocks.clear();
    model.blocks.reserve(nb);
    for (int32_t i = 0; i < nb; ++i) {
        model.blocks.push_back(TransformerStage::load(is));
    }
    model.output = ProjectionHead::load(is);
    return model;
}

} // namespace fet

