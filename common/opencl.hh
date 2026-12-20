#pragma once

#define CL_HPP_ENABLE_EXCEPTIONS
#define CL_HPP_TARGET_OPENCL_VERSION 120
#define CL_HPP_MINIMUM_OPENCL_VERSION 120
#if __has_include(<CL/opencl.hpp>)
#include <CL/opencl.hpp>
#else
#include <CL/cl2.hpp>
#endif

#include <algorithm>
#include <charconv>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

using clock_type = std::chrono::steady_clock;

struct OpenCL {
    cl::Device device;
    cl::Context context;
    cl::CommandQueue queue;
    cl::Program program;

    explicit OpenCL(const std::string& source, std::string options = "") {
        std::vector<cl::Platform> platforms;
        cl::Platform::get(&platforms);
        for (const auto& platform : platforms) {
            std::vector<cl::Device> devices;
            platform.getDevices(CL_DEVICE_TYPE_GPU, &devices);
            if (devices.empty()) continue;
            device = devices.front();
            std::clog << "Platform name: " << platform.getInfo<CL_PLATFORM_NAME>()
                      << "\nDevice name: " << device.getInfo<CL_DEVICE_NAME>() << '\n';
            context = cl::Context(device);
            queue = cl::CommandQueue(context, device);
            program = cl::Program(context, source);
            if (device.getInfo<CL_DEVICE_SINGLE_FP_CONFIG>() & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT)
                options += " -cl-fp32-correctly-rounded-divide-sqrt";
            try {
                program.build({device}, options.c_str());
            } catch (const cl::Error&) {
                std::cerr << program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device);
                throw;
            }
            return;
        }
        throw std::runtime_error("No OpenCL GPU found");
    }
};

inline size_t round_up(size_t n, size_t multiple) {
    return (n + multiple - 1) / multiple * multiple;
}

inline int positive_int(std::string_view arg, int limit) {
    int value;
    const auto end = arg.data() + arg.size();
    const auto parsed = std::from_chars(arg.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value <= 0 || value > limit)
        throw std::invalid_argument("Expected an integer in [1, " + std::to_string(limit) + "]");
    return value;
}

template<class Function>
int run(Function main_program) {
    try {
        main_program();
        return 0;
    } catch (const cl::Error& e) {
        std::cerr << "OpenCL error in " << e.what() << " (" << e.err() << ")\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
    }
    return 1;
}
