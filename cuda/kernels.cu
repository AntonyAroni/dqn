// kernels.cu
#include <cuda_runtime.h>

extern "C" __global__ void relu_inplace(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = x[i] > 0.0f ? x[i] : 0.0f;
    }
}

extern "C" __global__ void add_bias_inplace(float* x, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += b[i];
    }
}
