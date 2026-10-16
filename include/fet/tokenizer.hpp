#pragma once

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fet {

class BPETokenizer {
public:
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int> token_to_id;
    std::vector<std::pair<std::string, std::string>> merges;
    std::unordered_map<std::string, int> merge_rank;
    int unk_id = 0;

    void train(const std::string& file_path, int vocab_size, const std::vector<std::string>& special_tokens);
    std::vector<int> encode(const std::string& text) const;
    std::string decode(const std::vector<int>& ids, bool skip_special_tokens = true) const;

    void save(const std::string& path) const;
    static BPETokenizer load(const std::string& path);

private:
    std::vector<std::string> bpe_word(const std::string& word) const;
};

} // namespace fet

