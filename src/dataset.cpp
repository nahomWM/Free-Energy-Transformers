#include "fet/dataset.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>

namespace fet {

TokenDataset::TokenDataset(const std::string& bin_path, int block_size_)
    : block_size(block_size_) {
    std::ifstream is(bin_path, std::ios::binary);
    if (!is.is_open()) {
        throw std::runtime_error("Tokenized dataset not found: " + bin_path);
    }
    uint64_t count = 0;
    is.read(reinterpret_cast<char*>(&count), sizeof(count));
    tokens.resize(count);
    if (count > 0) {
        is.read(reinterpret_cast<char*>(tokens.data()), count * sizeof(int32_t));
    }
    int stride = block_size + 1;
    num_sequences = static_cast<int>(tokens.size()) / stride;
    tokens.resize(static_cast<size_t>(num_sequences) * stride);
}

void TokenDataset::save_tokens(const std::string& bin_path, const std::vector<int>& tokens) {
    std::filesystem::create_directories(std::filesystem::path(bin_path).parent_path());
    std::ofstream os(bin_path, std::ios::binary);
    if (!os.is_open()) {
        throw std::runtime_error("Cannot open output token file: " + bin_path);
    }
    uint64_t count = tokens.size();
    os.write(reinterpret_cast<const char*>(&count), sizeof(count));
    if (count > 0) {
        os.write(reinterpret_cast<const char*>(tokens.data()), count * sizeof(int32_t));
    }
}

std::vector<TokenBatch> TokenDataset::make_batches(
    int batch_size,
    bool shuffle,
    bool drop_last,
    unsigned int seed
) const {
    std::vector<int> indices(num_sequences);
    std::iota(indices.begin(), indices.end(), 0);
    if (shuffle) {
        std::mt19937 rng(seed);
        std::shuffle(indices.begin(), indices.end(), rng);
    }

    std::vector<TokenBatch> batches;
    int stride = block_size + 1;
    for (int start = 0; start < num_sequences; start += batch_size) {
        int end = std::min(start + batch_size, num_sequences);
        int cur_b = end - start;
        if (drop_last && cur_b < batch_size) break;

        TokenBatch batch;
        batch.batch_size = cur_b;
        batch.seq_len = block_size;
        batch.input_ids.resize(static_cast<size_t>(cur_b) * block_size);
        batch.target_ids.resize(static_cast<size_t>(cur_b) * block_size);

        for (int b = 0; b < cur_b; ++b) {
            int seq_idx = indices[start + b];
            const int* seq = &tokens[static_cast<size_t>(seq_idx) * stride];
            std::copy(seq, seq + block_size, &batch.input_ids[static_cast<size_t>(b) * block_size]);
            std::copy(seq + 1, seq + 1 + block_size, &batch.target_ids[static_cast<size_t>(b) * block_size]);
        }
        batches.push_back(std::move(batch));
    }
    return batches;
}

} // namespace fet

