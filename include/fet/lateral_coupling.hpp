#pragma once

#include "fet/tensor.hpp"
#include <fstream>
#include <random>

namespace fet {

// Anti-Hebbian lateral coupling for neural representation decorrelation.
class LateralCoupling {
public:
    int size = 0;
    float local_lr = 0.0f;
    Tensor W_lateral; // [size, size]

    LateralCoupling() = default;
    LateralCoupling(int size, float local_lr, std::mt19937& rng);

    // delta_x = error + x @ W_lateral
    Tensor forward(const Tensor& x, const Tensor& error) const;

    // Anti-Hebbian update: W_lateral += local_lr * (-x^T x), then row L2-normalize
    void update_weights(const Tensor& x);

    void set_learning_rate(float lr) { local_lr = lr; }

    void save(std::ofstream& os) const;
    static LateralCoupling load(std::ifstream& is);
};

} // namespace fet

