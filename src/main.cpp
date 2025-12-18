#include <iostream>
#include <vector>
#include <iomanip>

#include "q_network.hpp"
#include "gridworld.hpp"

int main() {
    try {
        GridWorld1D env(5);
        int state_dim = env.state_dim();
        int action_dim = env.action_dim();

        QNetwork qnet(state_dim, 64, action_dim);

        // Prueba de forward con el estado inicial (one-hot)
        std::vector<float> s = env.reset();
        auto q = qnet.forward(s);
        std::cout << "Q(s0) = ";
        for (float v : q) std::cout << std::fixed << std::setprecision(4) << v << ' ';
        std::cout << std::endl;

        // Unos pasos aleatorios mostrando valores Q
        for (int t = 0; t < 5; ++t) {
            int a = t % action_dim; // alterna acciones 0 y 1
            auto step = env.step(a);
            auto qv = qnet.forward(step.state);
            std::cout << "t=" << t << ", a=" << a << ", r=" << step.reward << ", done=" << step.done << ", Q=";
            for (float v : qv) std::cout << std::fixed << std::setprecision(4) << v << ' ';
            std::cout << std::endl;
            if (step.done) break;
        }

    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << std::endl;
        return 1;
    }
    return 0;
}
