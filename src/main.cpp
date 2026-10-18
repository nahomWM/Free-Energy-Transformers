#include "fet/config.hpp"
#include "fet/dataset.hpp"
#include "fet/fe_transformer.hpp"
#include "fet/tensor.hpp"
#include "fet/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace fet;

namespace {

std::string read_file_str(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) throw std::runtime_error("Cannot open file: " + path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

int cmd_prepare(const std::string& data_dir, int vocab_size) {
    std::string train_file = data_dir + "/train.csv";
    std::string valid_file = data_dir + "/validation.csv";
    std::string test_file  = data_dir + "/test.csv";

    if (!std::filesystem::exists(train_file)) {
        train_file = data_dir + "/train.txt";
        valid_file = data_dir + "/valid.txt";
        test_file  = data_dir + "/test.txt";
    }

    std::cout << "[INFO] Training BPE tokenizer on " << train_file << " (vocab_size=" << vocab_size << ")...\n";
    auto t0 = std::chrono::steady_clock::now();
    BPETokenizer tok;
    tok.train(train_file, vocab_size, {"[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"});
    tok.save("data/tokenizer.bin");
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "[INFO] Tokenizer saved to data/tokenizer.bin (" << std::fixed << std::setprecision(2) << sec << "s)\n";

    auto encode_split = [&](const std::string& name, const std::string& path) {
        auto s0 = std::chrono::steady_clock::now();
        std::vector<int> ids = tok.encode(read_file_str(path));
        std::string out_path = "data/encoded/" + name + ".bin";
        TokenDataset::save_tokens(out_path, ids);
        auto s1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(s1 - s0).count();
        std::cout << "[INFO] Encoded " << name << ": " << ids.size() << " tokens -> " << out_path
                  << " (" << std::fixed << std::setprecision(2) << dt << "s)\n";
    };

    encode_split("train", train_file);
    encode_split("valid", valid_file);
    encode_split("test", test_file);
    return 0;
}

std::pair<float, float> evaluate_dataset(
    FETransformer& model,
    const std::vector<TokenBatch>& batches,
    int max_batches = -1,
    bool verbose = true
) {
    double total_energy = 0.0;
    double total_ce = 0.0;
    int count = 0;

    int limit = (max_batches > 0 && max_batches < static_cast<int>(batches.size()))
        ? max_batches
        : static_cast<int>(batches.size());

    for (int i = 0; i < limit; ++i) {
        const auto& batch = batches[i];
        Tensor logits = model.forward(
            batch.target_ids, batch.input_ids,
            batch.batch_size, batch.seq_len,
            /*requires_update=*/false, /*use_kv_cache=*/false
        );
        float ce = cross_entropy_loss(logits, batch.target_ids, 0);
        float energy = model.compute_batch_energy();
        float ppl = ce < 100.0f ? std::exp(ce) : std::numeric_limits<float>::infinity();

        total_ce += ce;
        total_energy += energy;
        ++count;

        if (verbose && ((i + 1) % 10 == 0 || i + 1 == limit)) {
            std::cout << "  Eval Batch " << (i + 1) << "/" << limit
                      << " | Free Energy: " << std::fixed << std::setprecision(4) << energy
                      << " | Perplexity: " << ppl << "\n";
        }
    }

    float avg_energy = count > 0 ? static_cast<float>(total_energy / count) : 0.0f;
    float avg_ce = count > 0 ? static_cast<float>(total_ce / count) : 0.0f;
    float avg_ppl = avg_ce < 100.0f ? std::exp(avg_ce) : std::numeric_limits<float>::infinity();
    return {avg_energy, avg_ppl};
}

int cmd_train(int epochs_override, int max_batches) {
    FEConfig cfg = load_best_config();
    if (epochs_override > 0) cfg.num_epochs = epochs_override;

    std::filesystem::create_directories("logs");
    std::filesystem::create_directories("checkpoints");
    std::ofstream log_file("logs/training.log", std::ios::app);
    std::ofstream metrics_csv("logs/metrics.csv");
    metrics_csv << "epoch,train_energy,train_perplexity,valid_energy,valid_perplexity\n";

    TokenDataset train_ds("data/encoded/train.bin", cfg.block_size);
    TokenDataset valid_ds("data/encoded/valid.bin", cfg.block_size);

    FETransformer model(cfg);
    int global_step = 0;

    std::cout << "[INFO] Training Free-Energy Transformer | blocks=" << cfg.n_blocks
              << " n_embed=" << cfg.n_embed << " heads=" << cfg.num_heads
              << " T=" << cfg.inference_steps << " epochs=" << cfg.num_epochs << "\n";

    for (int epoch = 0; epoch < cfg.num_epochs; ++epoch) {
        auto batches = train_ds.make_batches(cfg.batch_size, true, true, cfg.seed + epoch);
        int limit = (max_batches > 0 && max_batches < static_cast<int>(batches.size()))
            ? max_batches
            : static_cast<int>(batches.size());

        double total_energy = 0.0;
        double total_ce = 0.0;
        int count = 0;

        auto ep_start = std::chrono::steady_clock::now();
        for (int b = 0; b < limit; ++b) {
            float lr = (global_step < cfg.warmup_steps)
                ? cfg.local_lr + (static_cast<float>(global_step) / cfg.warmup_steps) * (cfg.peak_lr - cfg.local_lr)
                : cfg.peak_lr;
            model.set_learning_rate(lr);
            ++global_step;

            const auto& batch = batches[b];
            Tensor logits = model.forward(
                batch.target_ids, batch.input_ids,
                batch.batch_size, batch.seq_len,
                /*requires_update=*/true, /*use_kv_cache=*/false
            );

            float ce = cross_entropy_loss(logits, batch.target_ids, 0);
            float energy = model.compute_batch_energy();
            float ppl = ce < 100.0f ? std::exp(ce) : std::numeric_limits<float>::infinity();

            total_ce += ce;
            total_energy += energy;
            ++count;

            if ((b + 1) % 10 == 0 || b + 1 == limit) {
                std::ostringstream msg;
                msg << "Epoch " << (epoch + 1) << "/" << cfg.num_epochs
                    << " | Batch " << (b + 1) << "/" << limit
                    << " | Free Energy: " << std::fixed << std::setprecision(4) << energy
                    << " | Perplexity: " << ppl;
                std::cout << "  " << msg.str() << "\n";
                log_file << msg.str() << "\n";
            }
        }

        float train_e = count > 0 ? static_cast<float>(total_energy / count) : 0.0f;
        float train_ce = count > 0 ? static_cast<float>(total_ce / count) : 0.0f;
        float train_ppl = train_ce < 100.0f ? std::exp(train_ce) : std::numeric_limits<float>::infinity();

        auto val_batches = valid_ds.make_batches(cfg.batch_size, false, false);
        auto [val_e, val_ppl] = evaluate_dataset(model, val_batches, max_batches > 0 ? std::max(1, max_batches / 2) : -1, false);

        auto ep_end = std::chrono::steady_clock::now();
        double ep_sec = std::chrono::duration<double>(ep_end - ep_start).count();

        std::cout << "[Epoch " << (epoch + 1) << "] Train Energy=" << std::fixed << std::setprecision(4) << train_e
                  << " | Train PPL=" << train_ppl
                  << " | Valid Energy=" << val_e
                  << " | Valid PPL=" << val_ppl
                  << " | Time=" << std::setprecision(2) << ep_sec << "s\n";

        metrics_csv << (epoch + 1) << "," << train_e << "," << train_ppl << "," << val_e << "," << val_ppl << "\n";
    }

    model.save_checkpoint("checkpoints/final_model.bin");
    std::cout << "[INFO] Saved checkpoint to checkpoints/final_model.bin\n";
