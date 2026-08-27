#include "fet/tensor.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace fet {

Tensor::Tensor(std::vector<int> shape_, float fill) : shape(std::move(shape_)) {
    size_t n = numel();
    data.assign(n, fill);
}

size_t Tensor::numel() const {
    if (shape.empty()) return 0;
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    return n;
}

int Tensor::size(int dim) const {
    if (dim < 0) dim += ndim();
    return shape.at(static_cast<size_t>(dim));
}

Tensor Tensor::zeros(std::vector<int> shape) {
    return Tensor(std::move(shape), 0.0f);
}

Tensor Tensor::ones(std::vector<int> shape) {
    return Tensor(std::move(shape), 1.0f);
}

Tensor Tensor::randn(std::vector<int> shape, std::mt19937& rng, float mean, float std) {
    Tensor t(std::move(shape));
    std::normal_distribution<float> dist(mean, std);
    for (float& v : t.data) v = dist(rng);
    return t;
}

Tensor Tensor::xavier_uniform(std::vector<int> shape, std::mt19937& rng) {
    Tensor t(std::move(shape));
    int fan_in = t.shape.size() >= 2 ? t.shape[1] : t.shape[0];
    int fan_out = t.shape[0];
    float bound = std::sqrt(6.0f / static_cast<float>(fan_in + fan_out));
    std::uniform_real_distribution<float> dist(-bound, bound);
    for (float& v : t.data) v = dist(rng);
    return t;
}

Tensor Tensor::view(std::vector<int> new_shape) const {
    size_t expected = numel();
    int neg_idx = -1;
    size_t known = 1;
    for (size_t i = 0; i < new_shape.size(); ++i) {
        if (new_shape[i] == -1) {
            neg_idx = static_cast<int>(i);
        } else {
            known *= static_cast<size_t>(new_shape[i]);
        }
    }
    if (neg_idx >= 0) {
        new_shape[neg_idx] = static_cast<int>(expected / known);
    }
    Tensor out = *this;
    out.shape = std::move(new_shape);
    assert(out.numel() == expected);
    return out;
}

Tensor Tensor::operator+(const Tensor& other) const {
    assert(data.size() == other.data.size());
    Tensor out(shape);
    const size_t n = data.size();
    #pragma omp parallel for schedule(static) if(n > 4096)
    for (size_t i = 0; i < n; ++i) {
        out.data[i] = data[i] + other.data[i];
    }
    return out;
}

Tensor Tensor::operator-(const Tensor& other) const {
    assert(data.size() == other.data.size());
    Tensor out(shape);
    const size_t n = data.size();
    #pragma omp parallel for schedule(static) if(n > 4096)
    for (size_t i = 0; i < n; ++i) {
        out.data[i] = data[i] - other.data[i];
    }
    return out;
}

Tensor Tensor::operator*(float scalar) const {
    Tensor out(shape);
    const size_t n = data.size();
    #pragma omp parallel for schedule(static) if(n > 4096)
    for (size_t i = 0; i < n; ++i) {
        out.data[i] = data[i] * scalar;
    }
    return out;
}

Tensor& Tensor::add_scaled_(const Tensor& other, float scale) {
    assert(data.size() == other.data.size());
    const size_t n = data.size();
    #pragma omp parallel for schedule(static) if(n > 4096)
    for (size_t i = 0; i < n; ++i) {
        data[i] += scale * other.data[i];
    }
    return *this;
}

Tensor& Tensor::clamp_(float min_val, float max_val) {
    const size_t n = data.size();
    #pragma omp parallel for schedule(static) if(n > 4096)
    for (size_t i = 0; i < n; ++i) {
        data[i] = std::clamp(data[i], min_val, max_val);
    }
    return *this;
}

Tensor Tensor::clamped(float min_val, float max_val) const {
    Tensor out = *this;
    out.clamp_(min_val, max_val);
    return out;
