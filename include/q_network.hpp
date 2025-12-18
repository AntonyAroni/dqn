// q_network.hpp
#pragma once

#include <vector>
#include <cstddef>
#include <cublas_v2.h>

class QNetwork {
public:
    QNetwork(int input_dim, int hidden_dim, int output_dim);
    ~QNetwork();

    // No copy
    QNetwork(const QNetwork&) = delete;
    QNetwork& operator=(const QNetwork&) = delete;

    // Forward para un único estado (batch=1). Devuelve vector de Q-values en host.
    std::vector<float> forward(const std::vector<float>& state);

    int input_dim() const { return in_; }
    int hidden_dim() const { return h_; }
    int output_dim() const { return out_; }

private:
    void allocate();
    void initialize();
    void destroy();

    int in_{0}, h_{0}, out_{0};

    // Pesos y bias en device
    float* d_W1_{nullptr}; // [h_ x in_]
    float* d_b1_{nullptr}; // [h_]
    float* d_W2_{nullptr}; // [out_ x h_]
    float* d_b2_{nullptr}; // [out_]

    // Buffers temporales en device
    float* d_x_{nullptr};   // [in_]
    float* d_h_{nullptr};   // [h_]
    float* d_y_{nullptr};   // [out_]

    cublasHandle_t handle_{};
};
