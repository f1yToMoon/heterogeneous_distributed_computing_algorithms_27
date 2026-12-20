#pragma once

// A work-group reduces all neighbours of one particle in the first two passes.
// The queue orders the three kernels, so each pass sees complete input fields.
constexpr char sph_source[] = R"CLC(
#pragma OPENCL FP_CONTRACT OFF
typedef struct {
    float2 position;
    float2 velocity;
    float2 force;
    float density;
    float pressure;
} Particle;

kernel void compute_density_and_pressure(global Particle* p, uint n,
                                         float h, float mass_poly6, float gas, float rest) {
    uint i = get_group_id(0), lane = get_local_id(0);
    float2 pos = p[i].position;
    float density = 0;
    for (uint j = lane; j < n; j += LANES) {
        float2 delta = p[j].position - pos;
        float sd = delta.x*delta.x + delta.y*delta.y;
        float d = h*h - sd;
        if (d > 0) density += mass_poly6 * (d*d*d);
    }
    local float sums[LANES];
    sums[lane] = density;
    for (uint stride = LANES/2; stride; stride /= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < stride) sums[lane] += sums[lane+stride];
    }
    if (lane != 0) return;
    density = sums[0];
    p[i].density = density;
    p[i].pressure = gas * (density - rest);
}

kernel void compute_forces(global Particle* p, uint n, float h, float mass,
                           float grad, float viscosity, float laplacian, float gravity) {
    uint i = get_group_id(0), lane = get_local_id(0);
    float2 pos = p[i].position, velocity = p[i].velocity;
    float2 pressure_force = 0, viscosity_force = 0;
    for (uint j = lane; j < n; j += LANES) {
        float2 delta = p[j].position - pos;
        float sd = delta.x*delta.x + delta.y*delta.y;
        if (i == j || sd >= h*h) continue;
        float r = sqrt(sd);
        float2 direction = r > 0 ? delta/r : (float2)(0);
        float d = h-r;
        pressure_force += -direction * mass * (p[i].pressure + p[j].pressure)
                          / (2.f*p[j].density) * grad * (d*d);
        viscosity_force += viscosity * mass * (p[j].velocity - velocity)
                           / p[j].density * laplacian * d;
    }
    local float4 sums[LANES];
    sums[lane] = (float4)(pressure_force, viscosity_force);
    for (uint stride = LANES/2; stride; stride /= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < stride) sums[lane] += sums[lane+stride];
    }
    if (lane == 0) p[i].force = sums[0].xy + sums[0].zw + (float2)(0, gravity*p[i].density);
}

kernel void compute_positions(global Particle* p, uint n, float h, float dt,
                              float damping, float2 bounds) {
    uint i = get_global_id(0);
    if (i >= n) return;
    float2 velocity = p[i].velocity + dt*p[i].force / p[i].density;
    float2 position = p[i].position + dt*velocity;
    for (int axis = 0; axis < 2; ++axis) {
        if (position[axis] < h) {
            velocity[axis] *= damping;
            position[axis] = h;
        }
        if (position[axis] + h > bounds[axis]) {
            velocity[axis] *= damping;
            position[axis] = bounds[axis]-h;
        }
    }
    p[i].position = position;
    p[i].velocity = velocity;
}
)CLC";
