#pragma once

#include <array>
#include <iomanip>
#include "opencl.hh"

inline void print_column_names(bool bandwidth = true) {
    for (auto name : {"function", "OpenMP", "OpenCL total", "OpenCL copy-in",
                      "OpenCL kernel", "OpenCL copy-out"})
        std::cout << std::setw(19) << name;
    if (bandwidth)
        std::cout << std::setw(19) << "OpenMP bandwidth" << std::setw(19) << "OpenCL bandwidth";
    std::cout << '\n';
}

// Use the median total sample so that the three printed phases add up to it.
template<class CPU, class Upload, class Compute, class Download, class Verify>
void profile(const char* name, size_t bytes, cl::CommandQueue& queue,
             CPU cpu, Upload upload, Compute compute, Download download, Verify verify) {
    using us = std::chrono::duration<double, std::micro>;
    struct Sample { double total, in, kernel, out; };
    std::array<double, 5> host;
    std::array<Sample, 5> device;
    for (int i = -1; i < int(host.size()); ++i) {
        auto t0 = clock_type::now();
        cpu();
        auto t1 = clock_type::now();
        upload();
        queue.finish();
        auto t2 = clock_type::now();
        compute();
        queue.finish();
        auto t3 = clock_type::now();
        download(); // blocking read
        auto t4 = clock_type::now();
        if (i < 0) { verify(); continue; } // warm-up
        host[i] = us(t1-t0).count();
        device[i] = {us(t4-t1).count(), us(t2-t1).count(), us(t3-t2).count(), us(t4-t3).count()};
    }
    verify();
    std::sort(host.begin(), host.end());
    std::sort(device.begin(), device.end(), [](auto a, auto b) { return a.total < b.total; });
    const auto cpu_time = host[host.size()/2];
    const auto gpu = device[device.size()/2];
    std::cout << std::fixed << std::setprecision(2) << std::setw(19) << name;
    for (double t : {cpu_time, gpu.total, gpu.in, gpu.kernel, gpu.out})
        std::cout << std::setw(17) << t << "us";
    if (bytes)
        for (double t : {cpu_time, gpu.kernel})
            std::cout << std::setw(15) << bytes/(1000.0*t) << "GB/s";
    std::cout << std::endl;
}
