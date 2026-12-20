#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>

#include "opencl.hh"
#include "color.hh"
#include "scene.hh"
#include "theora.hh"
#include "random.hh"
#include "trace.hh"

struct Settings {
    int width = 600, height = 400, frames = 60;
    bool benchmark = false;
};
constexpr int rays = 100;
const std::array<cl_float4,2> spheres{{
    {{0.f, 0.f, -1.f, 0.5f}}, {{0.f, -1000.5f, -1.f, 1000.f}}
}};

vec trace(ray r, const Object_group& objects, uint32_t& state) {
    float factor = 1;
    for (int depth=0; depth<50; ++depth) {
        Hit hit = objects.hit(r, 1e-3f, std::numeric_limits<float>::max());
        if (!hit) break;
        r = ray(hit.point, hit.normal + random_in_unit_sphere(state));
        factor *= 0.5f;
    }
    float t = 0.5f*(unit(r.direction())(1) + 1.0f);
    return factor*((1.0f-t)*vec(1.0f, 1.0f, 1.0f) + t*vec(0.5f, 0.7f, 1.0f));
}

template<class Draw>
void render(const Settings& s, const char* version, Draw draw) {
    Pixel_matrix<float> pixels(s.width, s.height);
    thx::screen_recorder recorder("out.ogv", s.width, s.height);
    Camera camera;
    if (s.benchmark) draw(pixels, camera, 0);
    std::clog << std::setw(20) << "Time step" << std::setw(20) << "No. of steps"
              << std::setw(20) << std::string(version) + " time" << '\n';
    double total = 0;
    for (int frame=1; frame<=s.frames; ++frame) {
        const auto start = clock_type::now();
        draw(pixels, camera, frame);
        const auto dt = std::chrono::duration<double, std::micro>(clock_type::now()-start).count();
        total += dt;
        std::clog << std::setw(20) << frame << std::setw(20) << s.frames
                  << std::fixed << std::setprecision(2) << std::setw(20) << dt << '\n';
        if (!s.benchmark) pixels.to_rgba(recorder.next_frame());
        camera.move(vec{0.f,0.f,0.1f});
    }
    recorder.finish();
    std::ofstream out("out.ppm");
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << pixels;
    out.close();
    std::clog << "Ray-tracing time: " << std::setprecision(6) << total*1e-6 << "s\n";
    if (!s.benchmark) std::clog << "Movie time: " << s.frames/60.f << "s\n";
}

void ray_tracing_cpu(const Settings& s) {
    Object_group objects;
    for (const auto& sphere : spheres)
        objects.add(std::make_unique<Sphere>(vec(sphere.s[0], sphere.s[1], sphere.s[2]), sphere.s[3]));

    render(s, "OpenMP", [&](auto& pixels, const Camera& camera, cl_uint frame) {
        #pragma omp parallel for schedule(dynamic)
        for (int j=0; j<s.height; ++j) {
            for (int i=0; i<s.width; ++i) {
                uint32_t state = j*s.width + i + frame*0x9e3779b9u;
                vec sum;
                for (int k=0; k<rays; ++k) {
                    float u = (i + uniform01(state))/s.width;
                    float v = (j + uniform01(state))/s.height;
                    sum += trace(camera.make_ray(u,v), objects, state);
                }
                sum /= float(rays);
                for (float& channel : sum) channel = std::sqrt(channel);
                pixels(i,j) = to_color(sum);
            }
        }
    });
}

cl_float4 pack(const vec& v) { return {{v[0],v[1],v[2],0.f}}; }

void ray_tracing_gpu(const Settings& s) {
    static_assert(sizeof(Color<float>) == 3*sizeof(float));
    const size_t bytes = s.width*s.height*sizeof(Color<float>);
    OpenCL gpu(ray_source);
    cl::Buffer output(gpu.context, CL_MEM_WRITE_ONLY, bytes);
    cl::Buffer scene(gpu.context, CL_MEM_READ_ONLY, sizeof(spheres));
    gpu.queue.enqueueWriteBuffer(scene, CL_TRUE, 0, sizeof(spheres), spheres.data());
    cl::Kernel kernel(gpu.program, "ray_tracing_gpu");
    kernel.setArg(0, output);
    kernel.setArg(1, scene);
    kernel.setArg(2, cl_int(spheres.size()));
    kernel.setArg(8, rays);
    render(s, "OpenCL", [&](auto& pixels, const Camera& camera, cl_uint frame) {
        kernel.setArg(3, pack(camera.corner()));
        kernel.setArg(4, pack(camera.horizontal()));
        kernel.setArg(5, pack(camera.vertical()));
        kernel.setArg(6, pack(camera.origin()));
        kernel.setArg(7, frame);
        gpu.queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(s.width,s.height));
        gpu.queue.enqueueReadBuffer(output, CL_TRUE, 0, bytes, &pixels[0]);
    });
}

int main(int argc, char** argv) {
    return run([&] {
        Settings s;
        if (argc > 1 && std::string_view(argv[argc-1]) == "--bench") {
            s.benchmark = true;
            --argc;
        }
        std::string mode = argc > 1 ? argv[1] : "cpu";
        if ((mode != "cpu" && mode != "gpu") || (argc > 2 && argc != 5))
            throw std::invalid_argument("Usage: ray-tracing [cpu|gpu [width height frames]] [--bench]");
        if (argc == 5) {
            s.width = positive_int(argv[2], 16384);
            s.height = positive_int(argv[3], 16384);
            s.frames = positive_int(argv[4], 1000000);
        }
        if (mode == "gpu") ray_tracing_gpu(s);
        else ray_tracing_cpu(s);
    });
}
