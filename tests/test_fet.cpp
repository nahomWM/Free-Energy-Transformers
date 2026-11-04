#include "fet/config.hpp"
#include "fet/dataset.hpp"
#include "fet/fe_transformer.hpp"
#include "fet/lateral_coupling.hpp"
#include "fet/tensor.hpp"
#include "fet/tokenizer.hpp"

#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <random>

using namespace fet;

void test_tensor_ops() {
    Tensor a({2, 3}, 1.5f);
    Tensor b({2, 3}, 2.5f);
    Tensor c = a + b;
    assert(std::abs(c.mean() - 4.0f) < 1e-5f);

    Tensor s = softmax_last(Tensor({2, 4}, 1.0f));
    for (float v : s.data) {
        assert(std::abs(v - 0.25f) < 1e-5f);
    }

    std::mt19937 rng(42);
    Tensor m1 = Tensor::randn({4, 6}, rng);
    Tensor m2 = Tensor::randn({5, 6}, rng);
    Tensor out = matmul_2d_trans_b(m1, m2);
    assert(out.shape[0] == 4 && out.shape[1] == 5);
    std::cout << "[PASS] test_tensor_ops\n";
}

void test_lateral_coupling() {
    std::mt19937 rng(42);
    LateralCoupling lc(8, 0.01f, rng);
    Tensor x = Tensor::randn({2, 4, 8}, rng);
    Tensor err = Tensor::randn({2, 4, 8}, rng);
    Tensor dx = lc.forward(x, err);
    assert(dx.shape == x.shape);
    lc.update_weights(x);
    // Check row L2 norm is ~1.0
    float sq = 0.0f;
    for (int c = 0; c < 8; ++c) sq += lc.W_lateral.at(0, c) * lc.W_lateral.at(0, c);
    assert(std::abs(std::sqrt(sq) - 1.0f) < 1e-4f);
    std::cout << "[PASS] test_lateral_coupling\n";
}

void test_fe_transformer_forward_and_checkpoint() {
    FEConfig cfg;
    cfg.vocab_size = 32;
    cfg.block_size = 8;
    cfg.n_embed = 16;
    cfg.num_heads = 4;
    cfg.n_blocks = 2;
    cfg.inference_steps = 2;
    cfg.batch_size = 2;

    FETransformer model(cfg);
    std::vector<int> in_ids(2 * 8, 1);
    std::vector<int> tgt_ids(2 * 8, 3);

    Tensor logits = model.forward(tgt_ids, in_ids, 2, 8, true, false);
    assert(logits.shape[0] == 2 && logits.shape[1] == 8 && logits.shape[2] == 32);

    float energy = model.compute_batch_energy();
    assert(std::isfinite(energy) && energy >= 0.0f);

    std::string ckpt = "/tmp/test_fet_ckpt.bin";
    model.save_checkpoint(ckpt);
    FETransformer loaded = FETransformer::load_checkpoint(ckpt, cfg);
    Tensor logits2 = loaded.forward(tgt_ids, in_ids, 2, 8, false, false);
    assert(logits2.shape == logits.shape);
    std::filesystem::remove(ckpt);
    std::cout << "[PASS] test_fe_transformer_forward_and_checkpoint\n";
}

void test_bpe_tokenizer() {
    std::string tmp_txt = "/tmp/test_fet_corpus.txt";
    {
        std::ofstream os(tmp_txt);
        os << "hello world hello free energy transformer free energy\n";
    }
    BPETokenizer tok;
    tok.train(tmp_txt, 32, {"[UNK]", "[PAD]"});
    auto ids = tok.encode("hello free energy");
    assert(!ids.empty());
    std::string decoded = tok.decode(ids, true);
    assert(!decoded.empty());
    std::filesystem::remove(tmp_txt);
    std::cout << "[PASS] test_bpe_tokenizer\n";
}

int main() {
    test_tensor_ops();
    test_lateral_coupling();
    test_fe_transformer_forward_and_checkpoint();
    test_bpe_tokenizer();
    std::cout << "All unit tests passed!\n";
    return 0;
}

