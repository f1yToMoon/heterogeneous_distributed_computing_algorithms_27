#pragma once

constexpr char ray_source[] = R"CLC(
float uniform01(uint* state) {
    *state = *state * 747796405u + 2891336453u;
    uint word = ((*state >> ((*state >> 28u) + 4u)) ^ *state) * 277803737u;
    return (((word >> 22u) ^ word) >> 8u) * 0x1p-24f;
}

float3 random_in_unit_sphere(uint* state) {
    float4 q;
    float s;
    do {
        for (int i = 0; i < 4; ++i) q[i] = 2.0f*uniform01(state) - 1.0f;
        s = dot(q,q);
    } while (s >= 1.0f || s == 0.0f);
    return (float3)(2*(q.y*q.w + q.x*q.z),
                    2*(q.z*q.w - q.x*q.y),
                    q.x*q.x + q.w*q.w - q.y*q.y - q.z*q.z) / s;
}

float3 trace(float3 origin, float3 direction, constant float4* spheres, int count,
             uint* state) {
    float factor = 1;
    for (int depth = 0; depth < 50; ++depth) {
        float nearest = FLT_MAX;
        int hit = -1;
        float a = dot(direction, direction);
        for (int i = 0; i < count; ++i) {
            float4 sphere = spheres[i];
            float3 oc = origin - sphere.xyz;
            float b = dot(oc, direction);
            float c = dot(oc, oc) - sphere.w*sphere.w;
            float d = b*b - a*c;
            if (d <= 0) continue;
            float root = sqrt(d);
            float t = (-b - root)/a;
            if (t <= 1e-3f) t = (-b + root)/a;
            if (t > 1e-3f && t < nearest) {
                nearest = t;
                hit = i;
            }
        }
        if (hit < 0) break;
        origin += nearest*direction;
        float3 normal = (origin - spheres[hit].xyz) / spheres[hit].w;
        direction = normal + random_in_unit_sphere(state);
        factor *= 0.5f;
    }
    float t = 0.5f * (normalize(direction).y + 1.0f);
    return factor * mix((float3)(1.0f), (float3)(0.5f, 0.7f, 1.0f), t);
}

kernel void ray_tracing_gpu(global float* pixels, constant float4* spheres, int count,
                            float4 corner, float4 horizontal, float4 vertical,
                            float4 eye, uint frame, int rays) {
    int i = get_global_id(0), j = get_global_id(1);
    int nx = get_global_size(0), ny = get_global_size(1);
    uint pixel = j*nx + i;
    uint state = pixel + frame*0x9e3779b9u;
    float3 sum = 0;
    for (int k = 0; k < rays; ++k) {
        float u = (i + uniform01(&state))/nx;
        float v = (j + uniform01(&state))/ny;
        float3 direction = corner.xyz + u*horizontal.xyz + v*vertical.xyz - eye.xyz;
        sum += trace(eye.xyz, direction, spheres, count, &state);
    }
    // vstore3 packs RGB into 12 bytes, unlike a padded OpenCL float3 array.
    vstore3(sqrt(sum / (float)rays), pixel, pixels);
}
)CLC";
