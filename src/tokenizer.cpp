#include "fet/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace fet {

static std::vector<std::string> split_whitespace(const std::string& text) {
    std::vector<std::string> words;
    std::istringstream iss(text);
    std::string w;
    while (iss >> w) {
        words.push_back(std::move(w));
    }
    return words;
}

static std::string pair_key(const std::string& a, const std::string& b) {
    return a + "\x1f" + b;
}

void BPETokenizer::train(
    const std::string& file_path,
    int vocab_size,
    const std::vector<std::string>& special_tokens
) {
    std::ifstream ifs(file_path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open training text: " + file_path);
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string text = ss.str();

    id_to_token.clear();
    token_to_id.clear();
    merges.clear();
    merge_rank.clear();

    for (const auto& st : special_tokens) {
        if (token_to_id.find(st) == token_to_id.end()) {
            int id = static_cast<int>(id_to_token.size());
            id_to_token.push_back(st);
            token_to_id[st] = id;
        }
    }
    unk_id = token_to_id.count("[UNK]") ? token_to_id["[UNK]"] : 0;

    std::unordered_map<std::string, int> word_freqs;
    for (const auto& w : split_whitespace(text)) {
        word_freqs[w]++;
        for (unsigned char c : w) {
            std::string ch(1, static_cast<char>(c));
            if (token_to_id.find(ch) == token_to_id.end()) {
                int id = static_cast<int>(id_to_token.size());
                id_to_token.push_back(ch);
                token_to_id[ch] = id;
            }
        }
    }

    struct WordEntry {
        std::vector<std::string> syms;
        int freq = 0;
    };
    std::vector<WordEntry> corpus;
    corpus.reserve(word_freqs.size());
    for (const auto& [w, f] : word_freqs) {
        WordEntry e;
        e.freq = f;
        for (char c : w) e.syms.emplace_back(1, c);
        corpus.push_back(std::move(e));
    }

    // Build initial pair counts and inverted index (pair -> set of word indices)
    std::unordered_map<std::string, long long> pair_counts;
    std::unordered_map<std::string, std::pair<std::string, std::string>> pair_strs;
    std::unordered_map<std::string, std::unordered_set<int>> pair_to_words;

    for (int wi = 0; wi < static_cast<int>(corpus.size()); ++wi) {
        const auto& entry = corpus[wi];
        for (size_t i = 0; i + 1 < entry.syms.size(); ++i) {
            std::string k = pair_key(entry.syms[i], entry.syms[i + 1]);
            pair_counts[k] += entry.freq;
            pair_strs.try_emplace(k, entry.syms[i], entry.syms[i + 1]);
            pair_to_words[k].insert(wi);
        }
    }

    struct HeapItem {
        long long count;
        std::string key;
        bool operator<(const HeapItem& o) const { return count < o.count; }
    };
    std::priority_queue<HeapItem> heap;
    for (const auto& [k, cnt] : pair_counts) {
        if (cnt > 0) heap.push({cnt, k});
    }

    while (static_cast<int>(id_to_token.size()) < vocab_size && !heap.empty()) {
        HeapItem top = heap.top();
        heap.pop();

        auto cnt_it = pair_counts.find(top.key);
        if (cnt_it == pair_counts.end() || cnt_it->second != top.count || top.count <= 0) {
            continue; // stale entry
        }

        auto [a, b] = pair_strs[top.key];
        std::string merged = a + b;

        int rank = static_cast<int>(merges.size());
        merges.emplace_back(a, b);
        merge_rank[top.key] = rank;

        if (token_to_id.find(merged) == token_to_id.end()) {
            int id = static_cast<int>(id_to_token.size());
            id_to_token.push_back(merged);
            token_to_id[merged] = id;
        }

        auto words_it = pair_to_words.find(top.key);
        if (words_it == pair_to_words.end()) {
            pair_counts[top.key] = 0;
            continue;
        }

        std::vector<int> affected(words_it->second.begin(), words_it->second.end());
        std::unordered_set<std::string> touched_keys;

        for (int wi : affected) {
            auto& entry = corpus[wi];
            if (entry.syms.size() < 2) continue;

            // Decrement all old pairs in this word
            for (size_t i = 0; i + 1 < entry.syms.size(); ++i) {
                std::string old_k = pair_key(entry.syms[i], entry.syms[i + 1]);
                pair_counts[old_k] -= entry.freq;
                touched_keys.insert(old_k);
                if (old_k != top.key) {
                    pair_to_words[old_k].erase(wi);
                }
            }

            // Merge (a, b) -> merged in this word
