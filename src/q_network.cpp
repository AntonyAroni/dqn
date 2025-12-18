// q_network.cpp
#include "q_network.hpp"

#include <cuda_runtime.h>
#include <curand.h>
#include <curand_kernel.h>
#include <random>
#include <stdexcept>
#include <cstring>

// Declaraciones de kernels CUDA definidos en cuda/kernels.cu
extern "C" void relu_inplace(float* x, int n);
extern "C" void add_bias_inplace(float* x, const float* b, int n);

static void checkCuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

static void checkCublas(cublasStatus_t st, const char* msg) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuBLAS error: ") + msg);
    }
}

QNetwork::QNetwork(int input_dim, int hidden_dim, int output_dim)
    : in_(input_dim), h_(hidden_dim), out_(output_dim) {
    if (in_ <= 0 || h_ <= 0 || out_ <= 0) throw std::invalid_argument("Dimensiones inválidas en QNetwork");
    allocate();
    checkCublas(cublasCreate(&handle_), "cublasCreate");
    initialize();
}

QNetwork::~QNetwork() {
    destroy();
}

void QNetwork::allocate() {
    size_t w1 = static_cast<size_t>(h_) * in_;
    size_t w2 = static_cast<size_t>(out_) * h_;
    checkCuda(cudaMalloc(&d_W1_, w1 * sizeof(float)), "cudaMalloc d_W1_");
    checkCuda(cudaMalloc(&d_b1_, h_ * sizeof(float)), "cudaMalloc d_b1_");
    checkCuda(cudaMalloc(&d_W2_, w2 * sizeof(float)), "cudaMalloc d_W2_");
    checkCuda(cudaMalloc(&d_b2_, out_ * sizeof(float)), "cudaMalloc d_b2_");

    checkCuda(cudaMalloc(&d_x_, in_ * sizeof(float)), "cudaMalloc d_x_");
    checkCuda(cudaMalloc(&d_h_, h_ * sizeof(float)), "cudaMalloc d_h_");
    checkCuda(cudaMalloc(&d_y_, out_ * sizeof(float)), "cudaMalloc d_y_");
}

void QNetwork::initialize() {
    // Inicialización Xavier/Glorot simple en host
    std::mt19937 rng(42);
    auto glorot = [&](int fan_in, int fan_out) {
        float limit = std::sqrt(6.0f / (fan_in + fan_out));
        std::uniform_real_distribution<float> dist(-limit, limit);
        return dist;
    };

    std::vector<float> W1(static_cast<size_t>(h_) * in_);
    std::vector<float> b1(h_, 0.0f);
    std::vector<float> W2(static_cast<size_t>(out_) * h_);
    std::vector<float> b2(out_, 0.0f);

    auto d1 = glorot(in_, h_);
    for (auto& v : W1) v = d1(rng);
    auto d2 = glorot(h_, out_);
    for (auto& v : W2) v = d2(rng);

    checkCuda(cudaMemcpy(d_W1_, W1.data(), W1.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy W1");
    checkCuda(cudaMemcpy(d_b1_, b1.data(), b1.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy b1");
    checkCuda(cudaMemcpy(d_W2_, W2.data(), W2.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy W2");
    checkCuda(cudaMemcpy(d_b2_, b2.data(), b2.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy b2");
}

void QNetwork::destroy() {
    if (handle_) {
        cublasDestroy(handle_);
        handle_ = nullptr;
    }
    cudaFree(d_W1_); cudaFree(d_b1_); cudaFree(d_W2_); cudaFree(d_b2_);
    cudaFree(d_x_);  cudaFree(d_h_);  cudaFree(d_y_);
}

std::vector<float> QNetwork::forward(const std::vector<float>& state) {
    if ((int)state.size() != in_) throw std::invalid_argument("state.size() != input_dim");

    // Copiar x
    checkCuda(cudaMemcpy(d_x_, state.data(), in_ * sizeof(float), cudaMemcpyHostToDevice), "memcpy x");

    // y1 = W1 * x  (dims: [h_ x in_] * [in_ x 1] => [h_ x 1])
    const float alpha = 1.0f, beta = 0.0f;
    // cuBLAS usa por defecto column-major; disponemos W como [h x in] en row-major conceptual.
    // Usaremos la transpuesta para adaptar: C = A * B con A(h x in), B(in x 1)
    // En column-major, podemos llamar con CUBLAS_OP_N y asegurar que las dimensiones m=h, n=1, k=in.
    checkCublas(cublasSgemm(handle_,
                            CUBLAS_OP_N, CUBLAS_OP_N,
                            h_, 1, in_,
                            &alpha,
                            d_W1_, h_,
                            d_x_, in_,
                            &beta,
                            d_h_, h_),
                "sgemm W1*x");

    // d_h_ += b1
    {
        int threads = 256;
        int blocks = (h_ + threads - 1) / threads;
        add_bias_inplace<<<blocks, threads>>>(d_h_, d_b1_, h_);
        checkCuda(cudaGetLastError(), "kernel add_bias_inplace b1");
    }

    // ReLU
    {
        int threads = 256;
        int blocks = (h_ + threads - 1) / threads;
        relu_inplace<<<blocks, threads>>>(d_h_, h_);
        checkCuda(cudaGetLastError(), "kernel relu_inplace");
    }

    // y = W2 * h  => [out_ x 1]
    checkCublas(cublasSgemm(handle_,
                            CUBLAS_OP_N, CUBLAS_OP_N,
                            out_, 1, h_,
                            &alpha,
                            d_W2_, out_,
                            d_h_, h_,
                            &beta,
                            d_y_, out_),
                "sgemm W2*h");

    // d_y_ += b2
    {
        int threads = 256;
        int blocks = (out_ + threads - 1) / threads;
        add_bias_inplace<<<blocks, threads>>>(d_y_, d_b2_, out_);
        checkCuda(cudaGetLastError(), "kernel add_bias_inplace b2");
    }

    std::vector<float> y(out_);
    checkCuda(cudaMemcpy(y.data(), d_y_, out_ * sizeof(float), cudaMemcpyDeviceToHost), "memcpy y->host");
    return y;
}
