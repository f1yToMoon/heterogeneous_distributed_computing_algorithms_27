#include "profile.hh"
#include "filter.hh"
#include "reduce-scan.hh"

constexpr char filter_source[] = R"CLC(
kernel void mark(global const float* input, global uint* prefix) {
    uint i = get_global_id(0);
    prefix[i] = input[i] > 0.0f;
}

kernel void scatter(global const float* input, global const uint* prefix, global float* output) {
    uint i = get_global_id(0);
    if (input[i] > 0.0f) output[prefix[i]-1] = input[i];
}
)CLC";

void profile_filter(OpenCL& gpu, const std::vector<float>& input) {
    const auto n = input.size();
    const auto bytes = n * sizeof(float);
    auto& q = gpu.queue;
    PrefixSum prefix(gpu);
    cl::Buffer data(gpu.context, CL_MEM_READ_ONLY, bytes);
    cl::Buffer indices(gpu.context, CL_MEM_READ_WRITE, n*sizeof(cl_uint));
    cl::Buffer output(gpu.context, CL_MEM_WRITE_ONLY, bytes), total;
    cl::Kernel mark(gpu.program, "mark"), scatter(gpu.program, "scatter");
    mark.setArg(0, data);
    mark.setArg(1, indices);
    scatter.setArg(0, data);
    scatter.setArg(1, indices);
    scatter.setArg(2, output);
    std::vector<float> expected, result(n);
    expected.reserve(n);
    cl_uint count = 0;
    profile("filter", 0, q,
        [&] {
            expected.clear();
            filter(input, expected, [](float x) { return x > 0; });
        },
        [&] { q.enqueueWriteBuffer(data, CL_FALSE, 0, bytes, input.data()); },
        [&] {
            q.enqueueNDRangeKernel(mark, cl::NullRange, cl::NDRange(n));
            total = prefix.enqueue(indices, n);
            q.enqueueNDRangeKernel(scatter, cl::NullRange, cl::NDRange(n));
        },
        [&] {
            q.enqueueReadBuffer(total, CL_TRUE, 0, sizeof(count), &count);
            if (count > n) throw std::runtime_error("Invalid output length");
            if (count) q.enqueueReadBuffer(output, CL_TRUE, 0, count*sizeof(float), result.data());
        },
        [&] {
            if (count != expected.size() || !std::equal(expected.begin(), expected.end(), result.begin()))
                throw std::runtime_error("Filter verification failed");
        });
}

int main(int argc, char** argv) {
    return run([&] {
        if (argc > 2) throw std::invalid_argument("Usage: filter [length|--check]");
        OpenCL gpu(std::string(scan_source) + filter_source, "-Dvalue_t=uint");
        print_column_names(false);
        if (argc == 2 && std::string_view(argv[1]) == "--check") {
            profile_filter(gpu, {0, -2, -0.f, -1});
            profile_filter(gpu, {1, 2, 1, 4});
            profile_filter(gpu, {-1, 2, 0, 3, 2, -8, 1});
        } else {
            int n = argc == 2 ? positive_int(argv[1], 1<<28) : 1024*1024;
            profile_filter(gpu, random_std_vector<float>(n));
        }
    });
}
