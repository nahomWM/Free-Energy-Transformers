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
