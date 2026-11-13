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
            std::vector<std::string> next_syms;
            next_syms.reserve(entry.syms.size());
            for (size_t i = 0; i < entry.syms.size(); ++i) {
                if (i + 1 < entry.syms.size() && entry.syms[i] == a && entry.syms[i + 1] == b) {
                    next_syms.push_back(merged);
                    ++i;
                } else {
                    next_syms.push_back(entry.syms[i]);
                }
            }
            entry.syms = std::move(next_syms);

            // Increment all new pairs in this word
            for (size_t i = 0; i + 1 < entry.syms.size(); ++i) {
                std::string new_k = pair_key(entry.syms[i], entry.syms[i + 1]);
                pair_counts[new_k] += entry.freq;
                pair_strs.try_emplace(new_k, entry.syms[i], entry.syms[i + 1]);
                pair_to_words[new_k].insert(wi);
                touched_keys.insert(new_k);
            }
        }

        pair_to_words.erase(top.key);
        pair_counts[top.key] = 0;

        for (const auto& tk : touched_keys) {
            long long c = pair_counts[tk];
            if (c > 0) heap.push({c, tk});
        }
    }
}

std::vector<std::string> BPETokenizer::bpe_word(const std::string& word) const {
    if (word.empty()) return {};
    std::vector<std::string> syms;
    syms.reserve(word.size());
    for (char c : word) syms.emplace_back(1, c);

    while (syms.size() >= 2) {
        int best_rank = std::numeric_limits<int>::max();
        size_t best_idx = syms.size();
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            auto it = merge_rank.find(pair_key(syms[i], syms[i + 1]));
            if (it != merge_rank.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == syms.size()) break;

        std::string merged = syms[best_idx] + syms[best_idx + 1];
        std::vector<std::string> next_syms;
        next_syms.reserve(syms.size() - 1);
        for (size_t i = 0; i < syms.size(); ++i) {
            if (i == best_idx) {
                next_syms.push_back(merged);
                ++i;
            } else {
                next_syms.push_back(syms[i]);
            }
        }
        syms = std::move(next_syms);
    }
    return syms;
}

std::vector<int> BPETokenizer::encode(const std::string& text) const {
    std::vector<int> ids;
    for (const auto& w : split_whitespace(text)) {
        for (const auto& sym : bpe_word(w)) {
            auto it = token_to_id.find(sym);
            ids.push_back(it != token_to_id.end() ? it->second : unk_id);
        }
    }
    return ids;
}

std::string BPETokenizer::decode(const std::vector<int>& ids, bool skip_special_tokens) const {
    std::string out;
    for (int id : ids) {
        if (id < 0 || id >= static_cast<int>(id_to_token.size())) continue;
        const std::string& tok = id_to_token[id];
        if (skip_special_tokens && (tok == "[UNK]" || tok == "[CLS]" || tok == "[SEP]" || tok == "[PAD]" || tok == "[MASK]")) {
            continue;
        }
        if (tok == "[EOS]") break;
        if (!out.empty()) out += ' ';
        out += tok;
    }
    return out;
}

void BPETokenizer::save(const std::string& path) const {
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    std::ofstream os(path, std::ios::binary);
    if (!os.is_open()) {
        throw std::runtime_error("Cannot save tokenizer to: " + path);
    }
    uint32_t vocab_n = static_cast<uint32_t>(id_to_token.size());
    os.write(reinterpret_cast<const char*>(&vocab_n), sizeof(vocab_n));
    for (const auto& tok : id_to_token) {
        uint32_t len = static_cast<uint32_t>(tok.size());
        os.write(reinterpret_cast<const char*>(&len), sizeof(len));
        os.write(tok.data(), len);
    }
    uint32_t merge_n = static_cast<uint32_t>(merges.size());
    os.write(reinterpret_cast<const char*>(&merge_n), sizeof(merge_n));
    for (const auto& [a, b] : merges) {
        uint32_t la = static_cast<uint32_t>(a.size());
        uint32_t lb = static_cast<uint32_t>(b.size());
        os.write(reinterpret_cast<const char*>(&la), sizeof(la));
        os.write(a.data(), la);
        os.write(reinterpret_cast<const char*>(&lb), sizeof(lb));
        os.write(b.data(), lb);
    }
}

BPETokenizer BPETokenizer::load(const std::string& path) {
    std::ifstream is(path, std::ios::binary);
    if (!is.is_open()) {
        throw std::runtime_error("Cannot load tokenizer from: " + path);
    }
    BPETokenizer tok;
    uint32_t vocab_n = 0;
    is.read(reinterpret_cast<char*>(&vocab_n), sizeof(vocab_n));
    tok.id_to_token.resize(vocab_n);
    for (uint32_t i = 0; i < vocab_n; ++i) {
        uint32_t len = 0;
        is.read(reinterpret_cast<char*>(&len), sizeof(len));
        tok.id_to_token[i].resize(len);
        is.read(tok.id_to_token[i].data(), len);
        tok.token_to_id[tok.id_to_token[i]] = static_cast<int>(i);
    }
    tok.unk_id = tok.token_to_id.count("[UNK]") ? tok.token_to_id["[UNK]"] : 0;

    uint32_t merge_n = 0;
    is.read(reinterpret_cast<char*>(&merge_n), sizeof(merge_n));
    tok.merges.reserve(merge_n);
    for (uint32_t i = 0; i < merge_n; ++i) {
        uint32_t la = 0, lb = 0;
        is.read(reinterpret_cast<char*>(&la), sizeof(la));
        std::string a(la, '\0');
        is.read(a.data(), la);
        is.read(reinterpret_cast<char*>(&lb), sizeof(lb));
        std::string b(lb, '\0');
        is.read(b.data(), lb);
        tok.merge_rank[pair_key(a, b)] = static_cast<int>(i);
        tok.merges.emplace_back(std::move(a), std::move(b));
    }
    return tok;
}

} // namespace fet
