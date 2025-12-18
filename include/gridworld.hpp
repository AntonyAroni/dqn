// gridworld.hpp
#pragma once

#include <vector>

// GridWorld 1D simple: posiciones 0..(N-1). Meta en N-1, inicio en 0.
// Acciones: 0=izquierda, 1=derecha.
class GridWorld1D {
public:
    explicit GridWorld1D(int length = 5) : N_(length) {}

    std::vector<float> reset();
    // step devuelve: next_state (one-hot), reward, done
    struct Step { std::vector<float> state; float reward; bool done; };
    Step step(int action);

    int state_dim() const { return N_; }
    int action_dim() const { return 2; }

private:
    int N_{5};
    int pos_{0};
};
