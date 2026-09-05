#pragma once

#include <string>
#include <vector>

namespace fet {

struct FEConfig {
    int vocab_size = 1024;
    int block_size = 208;
    int n_embed = 160;
    float dropout = 0.4546f;
    float local_lr = 0.00032238f;
    float peak_lr = 0.0032238f;
    int warmup_steps = 369;
    int inference_steps = 2; // T
    bool update_bias = false;
    int num_heads = 10;
    int n_blocks = 3;
    int batch_size = 8;
    int num_epochs = 5;
    std::string internal_energy_fn = "fe_quad";
    std::string output_energy_fn = "fe_quad";
    float combined_internal_weight = 0.50947f;
    float combined_output_weight = 0.49053f;
    float alpha = 0.5f;
    unsigned int seed = 42;

    int head_dim() const { return n_embed / num_heads; }
};

FEConfig load_best_config(const std::string& path = "tuning/tuning_results.txt");

} // namespace fet

