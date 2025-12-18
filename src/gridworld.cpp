// gridworld.cpp
#include "gridworld.hpp"

#include <algorithm>

static std::vector<float> one_hot(int n, int idx) {
    std::vector<float> v(n, 0.0f);
    if (idx >= 0 && idx < n) v[idx] = 1.0f;
    return v;
}

std::vector<float> GridWorld1D::reset() {
    pos_ = 0;
    return one_hot(N_, pos_);
}

GridWorld1D::Step GridWorld1D::step(int action) {
    if (action == 0) pos_ = std::max(0, pos_ - 1);
    else if (action == 1) pos_ = std::min(N_ - 1, pos_ + 1);

    bool done = (pos_ == N_ - 1);
    float reward = done ? 1.0f : -0.01f; // pequeño castigo por paso, recompensa al llegar
    return { one_hot(N_, pos_), reward, done };
}
