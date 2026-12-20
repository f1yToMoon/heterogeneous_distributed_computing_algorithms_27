#include "profile.hh"
#include "linear-algebra.hh"
#include "reduce-scan.hh"

void verify_sum(float expected, float result, size_t i) {
    // The tree and a serial accumulator round at different points.
    if (!(std::abs(result-expected) <= 1e-6f * std::max(1.f, std::abs(expected))))
        throw std::runtime_error("Incorrect sum at " + std::to_string(i) + ": expected "
                                 + std::to_string(expected) + ", got " + std::to_string(result));
}

int main(int argc, char** argv) {
    return run([&] {
        if (argc > 2) throw std::invalid_argument("Usage: reduce-scan [length]");
        const int n = argc == 2 ? positive_int(argv[1], 1<<28) : 1024*1024*10;
        OpenCL gpu(scan_source, "-Dvalue_t=float");
        PrefixSum prefix(gpu);
        auto input = random_vector<float>(gpu,n);
        auto& q = gpu.queue;
        const size_t bytes = n*sizeof(float);
        cl::Buffer data(gpu.context, CL_MEM_READ_WRITE, bytes), total;
        auto upload = [&] { q.enqueueWriteBuffer(data, CL_FALSE, 0, bytes, std::begin(input)); };

        print_column_names();
        float expected_sum = 0, sum = 0;
        profile("reduce", bytes+sizeof(float), q,
            [&] { expected_sum = reduce(std::begin(input), n); },
            upload,
            [&] { total = prefix.enqueue(data, n, true); },
            [&] { q.enqueueReadBuffer(total, CL_TRUE, 0, sizeof(sum), &sum); },
            [&] { verify_sum(expected_sum, sum, n-1); });

        Vector<float> expected(gpu,n), result(gpu,n);
        profile("scan-inclusive", 2*bytes, q,
            [&] { scan_inclusive(std::begin(input), std::begin(expected), n); },
            upload,
            [&] { prefix.enqueue(data, n); },
            [&] { q.enqueueReadBuffer(data, CL_TRUE, 0, bytes, std::begin(result)); },
            [&] { for (int i=0; i<n; ++i) verify_sum(expected(i), result(i), i); });
    });
}
