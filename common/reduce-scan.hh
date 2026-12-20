#pragma once
#include "opencl.hh"

// A double accumulator gives a reference even for ten million float inputs.
// Rounding each step back to float would lose low bits of long prefixes.
inline float reduce(const float* a, int n) {
    double sum = 0;
    #pragma omp simd reduction(+:sum)
    for (int i=0; i<n; ++i) sum += a[i];
    return float(sum);
}

inline void scan_inclusive(const float* a, float* out, int n) {
    double sum = 0;
    for (int i=0; i<n; ++i) {
        sum += a[i];
        out[i] = float(sum);
    }
}

// value_t is float for sums and uint for exact indices in stream compaction.
constexpr char scan_source[] = R"CLC(
#define WG 256
#define BLOCK (2*WG)
kernel void scan_blocks(global value_t* data, global value_t* totals,
                        uint n, int reduce_only) {
    const uint t = get_local_id(0);
    const uint i = get_group_id(0)*BLOCK + t;
    local value_t tree[BLOCK];
    value_t a = i < n ? data[i] : 0;
    value_t b = i+WG < n ? data[i+WG] : 0;
    tree[t] = a;
    tree[t+WG] = b;

    // Up-sweep. Missing elements of a partial block contribute zero.
    for (uint stride = 1; stride < BLOCK; stride *= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        uint j = (t+1)*2*stride - 1;
        if (j < BLOCK) tree[j] += tree[j-stride];
    }
    if (t == 0) {
        totals[get_group_id(0)] = tree[BLOCK-1];
        tree[BLOCK-1] = 0;
    }
    if (reduce_only) return;

    // Down-sweep produces an exclusive scan. Add the saved inputs for inclusive.
    for (uint stride = WG; stride; stride /= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        uint j = (t+1)*2*stride - 1;
        if (j < BLOCK) {
            value_t left = tree[j-stride];
            tree[j-stride] = tree[j];
            tree[j] += left;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (i < n) data[i] = tree[t] + a;
    if (i+WG < n) data[i+WG] = tree[t+WG] + b;
}

kernel void add_offsets(global value_t* data, global const value_t* totals, uint n) {
    uint i = get_global_id(0) + BLOCK;
    if (i < n) data[i] += totals[i/BLOCK - 1];
}
)CLC";

class PrefixSum {
    OpenCL& gpu;
    cl::Kernel blocks, offsets;
    static constexpr unsigned group = 256;
public:
    explicit PrefixSum(OpenCL& cl) : gpu(cl), blocks(cl.program, "scan_blocks"),
                                    offsets(cl.program, "add_offsets") {}

    // Only the launch sizes are calculated by the host. The last work-group
    // writes the scalar total on the device, including for multi-level scans.
    cl::Buffer enqueue(const cl::Buffer& data, cl_uint n, bool reduce_only = false) {
        const cl_uint count = (n + 2*group-1) / (2*group);
        cl::Buffer totals(gpu.context, CL_MEM_READ_WRITE, count*sizeof(cl_uint));
        blocks.setArg(0, data);
        blocks.setArg(1, totals);
        blocks.setArg(2, n);
        blocks.setArg(3, cl_int(reduce_only));
        gpu.queue.enqueueNDRangeKernel(blocks, cl::NullRange, cl::NDRange(count*group),
                                       cl::NDRange(group));
        if (count == 1) return totals;
        auto total = enqueue(totals, count, reduce_only);
        if (!reduce_only) {
            offsets.setArg(0, data);
            offsets.setArg(1, totals);
            offsets.setArg(2, n);
            gpu.queue.enqueueNDRangeKernel(offsets, cl::NullRange,
                cl::NDRange(round_up(n-2*group, group)), cl::NDRange(group));
        }
        return total;
    }
};
