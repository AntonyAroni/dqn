cmake_minimum_required(VERSION 3.20)
project(DQN LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

# Arquitectura para RTX 4050 Laptop (Ada, sm_89)
set(CMAKE_CUDA_ARCHITECTURES 89)

add_executable(DQN
        src/main.cpp
        src/q_network.cu
        src/gridworld.cpp
        cuda/kernels.cu)

target_include_directories(DQN PRIVATE include)

target_link_libraries(DQN PRIVATE CUDA::cudart CUDA::cublas)

set_target_properties(DQN PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)
