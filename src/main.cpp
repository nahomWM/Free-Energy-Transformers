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
    return 0;
}

int cmd_eval(int max_batches) {
    FEConfig cfg = load_best_config();
    FETransformer model = FETransformer::load_checkpoint("checkpoints/final_model.bin", cfg);
    TokenDataset test_ds("data/encoded/test.bin", cfg.block_size);
    auto test_batches = test_ds.make_batches(cfg.batch_size, false, false);

    auto t0 = std::chrono::steady_clock::now();
    auto [avg_e, avg_ppl] = evaluate_dataset(model, test_batches, max_batches, true);
    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    std::cout << "[EVAL] Avg Free Energy: " << std::fixed << std::setprecision(4) << avg_e
              << " | Avg Perplexity: " << avg_ppl
              << " | Elapsed: " << std::setprecision(2) << elapsed << "s\n";
    return 0;
}

int cmd_generate(const std::string& prompt, int max_tokens, float temperature) {
    FEConfig cfg = load_best_config();
    FETransformer model = FETransformer::load_checkpoint("checkpoints/final_model.bin", cfg);
    BPETokenizer tok = BPETokenizer::load("data/tokenizer.bin");

    std::vector<int> ids = prompt.empty() ? std::vector<int>{0} : tok.encode(prompt);
    if (ids.empty()) ids.push_back(0);

    model.clear_kv_caches();
    std::mt19937 rng(cfg.seed);

    for (int step = 0; step < max_tokens; ++step) {
        int start = std::max(0, static_cast<int>(ids.size()) - cfg.block_size);
        std::vector<int> ctx(ids.begin() + start, ids.end());
        int S = static_cast<int>(ctx.size());

        Tensor logits = model.forward(ctx, ctx, 1, S, /*requires_update=*/false, /*use_kv_cache=*/false);
        int V = cfg.vocab_size;
        Tensor last_logits({1, V});
        const float* src = &logits.data[(S - 1) * V];
        for (int v = 0; v < V; ++v) last_logits.data[v] = src[v] / temperature;
        Tensor probs = softmax_last(last_logits);

        std::discrete_distribution<int> dist(probs.data.begin(), probs.data.end());
        int next_id = dist(rng);
        ids.push_back(next_id);
        if (next_id < static_cast<int>(tok.id_to_token.size()) && tok.id_to_token[next_id] == "[EOS]") {
            break;
        }
    }

    std::cout << "[GENERATED]: " << tok.decode(ids, true) << "\n";
    return 0;
}

int cmd_benchmark(const std::string& mode) {
    FEConfig cfg = load_best_config();
    cfg.batch_size = 2;
    cfg.block_size = 32;
    std::vector<int> dummy_in(cfg.batch_size * cfg.block_size, 1);
    std::vector<int> dummy_tgt(cfg.batch_size * cfg.block_size, 2);

    std::cout << "[BENCHMARK] Mode=" << mode << " (1 warmup + 5 timed runs)\n";
    if (mode == "steps" || mode == "all") {
        for (int T : {1, 2, 4, 6}) {
            FEConfig c = cfg;
            c.inference_steps = T;
            FETransformer m(c);
            // Warmup
            m.forward(dummy_tgt, dummy_in, c.batch_size, c.block_size, true, false);
            std::vector<double> times_ms;
            float last_e = 0.0f;
            for (int r = 0; r < 5; ++r) {
                FETransformer mr(c);
                auto t0 = std::chrono::steady_clock::now();
                mr.forward(dummy_tgt, dummy_in, c.batch_size, c.block_size, true, false);
                auto t1 = std::chrono::steady_clock::now();
                times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                last_e = mr.compute_batch_energy();
            }
            double mean = std::accumulate(times_ms.begin(), times_ms.end(), 0.0) / times_ms.size();
            double var = 0.0;
            for (double v : times_ms) var += (v - mean) * (v - mean);
            double std_ms = std::sqrt(var / times_ms.size());
            std::cout << "  T=" << T << " | Mean=" << std::fixed << std::setprecision(2) << mean
                      << " ms | Std=" << std_ms << " ms | Free Energy=" << std::setprecision(4) << last_e << "\n";
        }
    }
    if (mode == "blocks" || mode == "all") {
        for (int nb : {1, 2, 3, 4}) {
            FEConfig c = cfg;
            c.n_blocks = nb;
            FETransformer m(c);
            auto t0 = std::chrono::steady_clock::now();
            m.forward(dummy_tgt, dummy_in, c.batch_size, c.block_size, true, false);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::cout << "  n_blocks=" << nb << " | Time=" << std::fixed << std::setprecision(2) << ms
                      << " ms | Free Energy=" << std::setprecision(4) << m.compute_batch_energy() << "\n";
        }
    }
    return 0;
}

int cmd_tune(int n_trials, int max_batches) {
    std::filesystem::create_directories("tuning");
    TokenDataset train_ds("data/encoded/train.bin", 64);
    TokenDataset valid_ds("data/encoded/valid.bin", 64);

    std::mt19937 rng(42);
    std::ofstream trials_out("tuning/tuning_trials.txt");

    float best_score = std::numeric_limits<float>::infinity();
    FEConfig best_cfg;

    for (int trial = 0; trial < n_trials; ++trial) {
        FEConfig cfg;
        cfg.block_size = 64;
        cfg.n_embed = (trial % 2 == 0) ? 128 : 160;
        cfg.num_heads = (cfg.n_embed == 128) ? 8 : 10;
        cfg.n_blocks = 2 + (trial % 2);
        cfg.inference_steps = 2 + (trial % 3);
        std::uniform_real_distribution<float> lr_dist(1e-4f, 5e-3f);
        cfg.peak_lr = lr_dist(rng);
        cfg.local_lr = cfg.peak_lr * 0.1f;

        FETransformer model(cfg);
        auto train_batches = train_ds.make_batches(cfg.batch_size, true, true, 42 + trial);
        int limit = std::min(max_batches, static_cast<int>(train_batches.size()));
        for (int b = 0; b < limit; ++b) {
            model.forward(train_batches[b].target_ids, train_batches[b].input_ids,
                          train_batches[b].batch_size, train_batches[b].seq_len, true, false);
        }

        auto val_batches = valid_ds.make_batches(cfg.batch_size, false, false);
        auto [val_e, val_ppl] = evaluate_dataset(model, val_batches, std::max(1, max_batches / 2), false);
        float score = val_e + 0.001f * val_ppl;

        trials_out << "Trial " << trial << ": n_embed=" << cfg.n_embed << " n_blocks=" << cfg.n_blocks
                   << " T=" << cfg.inference_steps << " lr=" << cfg.peak_lr
                   << " -> Energy=" << val_e << " PPL=" << val_ppl << " Score=" << score << "\n";
        std::cout << "[TUNE] Trial " << (trial + 1) << "/" << n_trials
                  << " | Energy=" << val_e << " | PPL=" << val_ppl << "\n";

        if (score < best_score) {
            best_score = score;
            best_cfg = cfg;
        }
    }

    std::ofstream best_out("tuning/tuning_results.txt");
    best_out << "FREE-ENERGY OPTIMIZATION RESULTS\n"
             << "================================\n"
             << "Best combined score: " << best_score << "\n\n"
             << "vocab_size: " << best_cfg.vocab_size << "\n"
             << "block_size: " << best_cfg.block_size << "\n"
             << "lr: " << best_cfg.local_lr << "\n"
             << "peak_learning_rate: " << best_cfg.peak_lr << "\n"
             << "warmup_steps: " << best_cfg.warmup_steps << "\n"
             << "n_embed: " << best_cfg.n_embed << "\n"
             << "dropout: " << best_cfg.dropout << "\n"
             << "T: " << best_cfg.inference_steps << "\n"
             << "update_bias: " << (best_cfg.update_bias ? "True" : "False") << "\n"
             << "num_heads: " << best_cfg.num_heads << "\n"
             << "n_blocks: " << best_cfg.n_blocks << "\n"
             << "batch_size: " << best_cfg.batch_size << "\n"
             << "num_epochs: " << best_cfg.num_epochs << "\n"
             << "internal_energy_fn_name: " << best_cfg.internal_energy_fn << "\n"
             << "output_energy_fn_name: " << best_cfg.output_energy_fn << "\n"
             << "combined_internal_weight: " << best_cfg.combined_internal_weight << "\n"
             << "combined_output_weight: " << best_cfg.combined_output_weight << "\n"
             << "alpha: " << best_cfg.alpha << "\n";
    std::cout << "[TUNE] Saved best configuration to tuning/tuning_results.txt\n";
    return 0;
}

void print_usage() {
    std::cout << "Free-Energy Transformers (FET) CLI\n"
              << "Usage:\n"
              << "  fet prepare   [--data_dir DIR] [--vocab_size N]\n"
              << "  fet train     [--epochs N] [--max_batches N]\n"
              << "  fet eval      [--max_batches N]\n"
              << "  fet generate  [--prompt TEXT] [--max_tokens N] [--temperature F]\n"
              << "  fet benchmark [--mode steps|blocks|all]\n"
              << "  fet tune      [--trials N] [--max_batches N]\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string cmd = argv[1];
    std::string data_dir = "data/tiny_shakespear";
    int vocab_size = 1024;
    int epochs = -1;
    int max_batches = -1;
    std::string prompt;
    int max_tokens = 50;
    float temperature = 0.8f;
    std::string bench_mode = "all";
    int trials = 5;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
            return argv[++i];
        };
        if (arg == "--data_dir") data_dir = next_val(arg);
        else if (arg == "--vocab_size") vocab_size = std::stoi(next_val(arg));
        else if (arg == "--epochs") epochs = std::stoi(next_val(arg));
        else if (arg == "--max_batches") max_batches = std::stoi(next_val(arg));
        else if (arg == "--prompt") prompt = next_val(arg);
        else if (arg == "--max_tokens") max_tokens = std::stoi(next_val(arg));
        else if (arg == "--temperature") temperature = std::stof(next_val(arg));
        else if (arg == "--mode") bench_mode = next_val(arg);
        else if (arg == "--trials") trials = std::stoi(next_val(arg));
    }

    try {
        if (cmd == "prepare") return cmd_prepare(data_dir, vocab_size);
        if (cmd == "train") return cmd_train(epochs, max_batches);
        if (cmd == "eval") return cmd_eval(max_batches);
        if (cmd == "generate") return cmd_generate(prompt, max_tokens, temperature);
        if (cmd == "benchmark") return cmd_benchmark(bench_mode);
        if (cmd == "tune") return cmd_tune(trials, max_batches > 0 ? max_batches : 5);
        print_usage();
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "[ERROR] " << ex.what() << "\n";
        return 1;
    }
}

