#pragma once

#include <cstdint>
#include "scene.hh"

// PCG RXS-M-XS. Identical streams per pixel and frame, independent of OpenMP scheduling.
inline float uniform01(uint32_t& state) {
    state = state * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (((word >> 22u) ^ word) >> 8u) * 0x1p-24f;
}

inline vec random_in_unit_sphere(uint32_t& state) {
    Vector<float,4> x;
    float square_x;
    do {
        for (auto& v : x) v = 2.f*uniform01(state) - 1.f;
        square_x = square(x);
    } while (square_x >= 1.f || square_x == 0.f);
    return vec{2*(x(1)*x(3)+x(0)*x(2)),
               2*(x(2)*x(3)-x(0)*x(1)),
               x(0)*x(0)+x(3)*x(3)-x(1)*x(1)-x(2)*x(2)}/square_x;
}
