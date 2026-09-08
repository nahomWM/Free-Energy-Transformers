#include "fet/lateral_coupling.hpp"

#include <cassert>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace fet {

LateralCoupling::LateralCoupling(int size_, float local_lr_, std::mt19937& rng)
    : size(size_), local_lr(local_lr_) {
    W_lateral = Tensor::xavier_uniform({size, size}, rng);
}

Tensor LateralCoupling::forward(const Tensor& x, const Tensor& error) const {
    // x: [B, S, H], W_lateral: [H, H]
    Tensor x_latent = matmul_3d_2d_no_trans(x, W_lateral);
    return error + x_latent;
}

void LateralCoupling::update_weights(const Tensor& x) {
    // x: [B, S, H]
    int B = x.shape[0], S = x.shape[1], H = x.shape[2];
    int M = B * S;
    assert(H == size);

    Tensor anti_hebbian({H, H}, 0.0f);
    #pragma omp parallel for collapse(2) schedule(static) if(H * H > 1024)
    for (int h = 0; h < H; ++h) {
        for (int v = 0; v < H; ++v) {
            float acc = 0.0f;
