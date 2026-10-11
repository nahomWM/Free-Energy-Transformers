#pragma once

#include <string>
#include <vector>

namespace fet {

struct TokenBatch {
    std::vector<int> input_ids;  // [B * block_size]
    std::vector<int> target_ids; // [B * block_size]
    int batch_size = 0;
    int seq_len = 0;
};

class TokenDataset {
public:
    int block_size = 0;
    std::vector<int> tokens;
    int num_sequences = 0;

    TokenDataset() = default;
    TokenDataset(const std::string& bin_path, int block_size);

    static void save_tokens(const std::string& bin_path, const std::vector<int>& tokens);
    std::vector<TokenBatch> make_batches(int batch_size, bool shuffle, bool drop_last, unsigned int seed = 42) const;
};

} // namespace fet

