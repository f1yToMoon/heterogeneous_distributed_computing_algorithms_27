#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

#include <GL/glew.h>
#include <GL/glut.h>
#include <png.h>
#include "opencl.hh"
#include "kernels.hh"

#include "opengl.hh"
#include "vector.hh"

using vec2 = Vector<float,2>;

// Original code: https://github.com/cerrno/mueller-sph
constexpr const float kernel_radius = 16;
constexpr const float particle_mass = 65;
constexpr const float poly6 = 315.f/(65.f*float(M_PI)*std::pow(kernel_radius,9));
constexpr const float spiky_grad = -45.f/(float(M_PI)*std::pow(kernel_radius,6));
constexpr const float visc_laplacian = 45.f/(float(M_PI)*std::pow(kernel_radius,6));
constexpr const float gas_const = 2000.f;
constexpr const float rest_density = 1000.f;
constexpr const float visc_const = 250.f;
constexpr const vec2 G(0.f, 12000*-9.8f);

constexpr float time_step = 0.0008f, damping = -0.5f;

struct alignas(8) Particle {

    vec2 position;
    vec2 velocity;
    vec2 force;
    float density{};
    float pressure{};

    Particle() = default;
    inline explicit Particle(vec2 x): position(x) {}

};

static_assert(std::is_trivially_copyable_v<Particle> && sizeof(Particle) == 8*sizeof(float));
std::vector<Particle> particles;

void generate_particles(int count = 340) {
    std::mt19937 prng(42u + particles.size());
    std::uniform_real_distribution<float> jitter(-1.f,1.f);
    // Each group of 340 reproduces the original 17 x 20 block at 800 x 600.
    for (int i=0; i<count; ++i) {
        float x = window_width*0.25f + ((i/20)%17)*1.5f*kernel_radius;
        float y = window_height*0.20f + (i%20)*1.5f*kernel_radius;
        particles.emplace_back(vec2{x+jitter(prng),y+jitter(prng)});
    }
    std::clog << "No. of particles: " << particles.size() << '\n';
}

// Match the group reduction order so tiny round-off differences do not
// change the motion of the liquid after hundreds of time steps.
constexpr int lanes = 32;
template<class T>
T group_sum(std::array<T,lanes>& sums) {
    for (int stride=lanes/2; stride>0; stride/=2)
        for (int j=0; j<stride; ++j) sums[j] += sums[j+stride];
    return sums[0];
}

void compute_density_and_pressure() {
    const auto kernel_radius_squared = kernel_radius*kernel_radius;
    #pragma omp parallel for schedule(dynamic)
    for (auto& a : particles) {
        std::array<float,lanes> sums{};
        for (size_t j=0; j<particles.size(); ++j) {
            const auto& b = particles[j];
            auto sd = square(b.position-a.position);
            if (sd < kernel_radius_squared) {
                const float d = kernel_radius_squared-sd;
                sums[j%lanes] += particle_mass*poly6*(d*d*d);
            }
        }
        a.density = group_sum(sums);
        a.pressure = gas_const*(a.density - rest_density);
    }
}

void compute_forces() {
    #pragma omp parallel for schedule(dynamic)
    for (auto& a : particles) {
        std::array<vec2,lanes> pressure_force{}, viscosity_force{};
        for (size_t j=0; j<particles.size(); ++j) {
            const auto& b = particles[j];
            if (&a == &b) { continue; }
            auto delta = b.position - a.position;
            auto sd = square(delta);
            if (sd < kernel_radius*kernel_radius) {
                const float r = std::sqrt(sd), d = kernel_radius-r;
                const auto direction = r > 0 ? delta/r : vec2{};
                pressure_force[j%lanes] += -direction*particle_mass*(a.pressure + b.pressure)
                    / (2.f * b.density)
                    * spiky_grad*(d*d);
                viscosity_force[j%lanes] += visc_const*particle_mass*(b.velocity - a.velocity)
                    / b.density * visc_laplacian*(kernel_radius-r);
            }
        }
        vec2 gravity_force = G * a.density;
        a.force = group_sum(pressure_force) + group_sum(viscosity_force) + gravity_force;
    }
}

void compute_positions() {
    const float eps = kernel_radius;
    #pragma omp parallel for
    for (auto& p : particles) {
        // forward Euler integration
        p.velocity += time_step*p.force/p.density;
        p.position += time_step*p.velocity;
        // enforce boundary conditions
        if (p.position(0)-eps < 0.0f) {
            p.velocity(0) *= damping;
            p.position(0) = eps;
        }
        if (p.position(0)+eps > window_width) {
            p.velocity(0) *= damping;
            p.position(0) = window_width-eps;
        }
        if (p.position(1)-eps < 0.0f) {
            p.velocity(1) *= damping;
            p.position(1) = eps;
        }
        if (p.position(1)+eps > window_height) {
            p.velocity(1) *= damping;
            p.position(1) = window_height-eps;
        }
    }
}

void on_display() {
    glClear(GL_COLOR_BUFFER_BIT);
    glLoadIdentity();
    gluOrtho2D(0, window_width, 0, window_height);
    glColor4f(0.2f, 0.6f, 1.0f, 1);
    glBegin(GL_POINTS);
    for (const auto& particle : particles) {
        glVertex2f(particle.position(0), particle.position(1));
    }
    glEnd();
    glReadPixels(0, 0, recorder.width(), recorder.height(), GL_RGBA, GL_UNSIGNED_BYTE,
                 recorder.next_frame());
    glutSwapBuffers();
}

class GpuSimulation {
    OpenCL gpu{sph_source, "-DLANES=" + std::to_string(lanes)};
    cl::Kernel density{gpu.program, "compute_density_and_pressure"};
    cl::Kernel forces{gpu.program, "compute_forces"};
    cl::Kernel positions{gpu.program, "compute_positions"};
    cl::Buffer data;
public:
    GpuSimulation() {
        density.setArg(3, particle_mass*poly6);
        density.setArg(4, gas_const);
        density.setArg(5, rest_density);
        forces.setArg(3, particle_mass);
        forces.setArg(4, spiky_grad);
        forces.setArg(5, visc_const);
        forces.setArg(6, visc_laplacian);
        forces.setArg(7, G(1));
        positions.setArg(3, time_step);
        positions.setArg(4, damping);
    }

    void upload() {
        const size_t bytes = particles.size()*sizeof(Particle);
        data = cl::Buffer(gpu.context, CL_MEM_READ_WRITE, bytes);
        gpu.queue.enqueueWriteBuffer(data, CL_TRUE, 0, bytes, particles.data());
        for (auto k : {&density, &forces, &positions}) {
            k->setArg(0, data);
            k->setArg(1, cl_uint(particles.size()));
            k->setArg(2, kernel_radius);
        }
    }

    void step() {
        const auto n = particles.size();
        const cl_float2 bounds{{float(window_width), float(window_height)}};
        positions.setArg(5, bounds);
        for (auto k : {&density, &forces})
            gpu.queue.enqueueNDRangeKernel(*k, cl::NullRange, cl::NDRange(n*lanes), cl::NDRange(lanes));
        gpu.queue.enqueueNDRangeKernel(positions, cl::NullRange, cl::NDRange(n));
        gpu.queue.enqueueReadBuffer(data, CL_TRUE, 0, n*sizeof(Particle), particles.data());
    }
};

std::unique_ptr<GpuSimulation> simulation;

void cpu_step() {
    compute_density_and_pressure();
    compute_forces();
    compute_positions();
}

void frame() {
    auto t0 = clock_type::now();
    if (simulation) simulation->step();
    else cpu_step();
    double dt = std::chrono::duration<double>(clock_type::now()-t0).count();
    std::clog << std::setw(20) << dt << std::setw(20) << 1.0/dt << '\n';
}

void on_idle() {
    frame();
    glutPostRedisplay();
}

void on_keyboard(unsigned char c, int, int) {
    if (c == 27) { recorder.finish(); std::exit(0); }
    if (c == 'r' || c == 'R') particles.clear();
    else if (c != ' ') return;
    generate_particles();
    if (simulation) simulation->upload();
}

// Rasterise the same blue points as the OpenGL view without a running X server.
void save_image() {
    const int w = window_width, h = window_height;
    std::vector<unsigned char> rgb(w*h*3, 230);
    const int radius = int(kernel_radius/2);
    for (const auto& p : particles) {
        float x = p.position(0), y = h-1-p.position(1);
        if (!std::isfinite(x) || !std::isfinite(y) || x < 0 || x >= w || y < 0 || y >= h)
            throw std::runtime_error("Invalid particle position");
        for (int j=int(y)-radius; j<=int(y)+radius; ++j) {
            for (int i=int(x)-radius; i<=int(x)+radius; ++i) {
                if (i<0 || i>=w || j<0 || j>=h) continue;
                if ((i-x)*(i-x)+(j-y)*(j-y) > radius*radius) continue;
                auto offset = 3*(j*w+i);
                rgb[offset] = 51;
                rgb[offset+1] = 153;
                rgb[offset+2] = 255;
            }
        }
    }
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = w;
    image.height = h;
    image.format = PNG_FORMAT_RGB;
    if (!png_image_write_to_file(&image, "out.png", 0, rgb.data(), 0, nullptr))
        throw std::runtime_error(image.message);
}

int main(int argc, char** argv) {
    return run([&] {
        std::string mode = argc > 1 ? argv[1] : "cpu";
        if ((mode != "cpu" && mode != "gpu") || (argc > 2 && argc != 4))
            throw std::invalid_argument("Usage: sph [cpu|gpu [particles frames]]");
        const int n = argc == 4 ? positive_int(argv[2], 1000000) : 340;
        const int frames = argc == 4 ? positive_int(argv[3], 1000000) : 0;
        generate_particles(n);
        if (mode == "gpu") {
            simulation = std::make_unique<GpuSimulation>();
            simulation->upload();
        }
        std::clog << std::setw(20) << "Frame duration" << std::setw(20) << "Frames per second" << '\n';
        if (frames) {
            const auto initial = particles;
            if (simulation) simulation->step();
            else cpu_step();
            particles = initial;
            if (simulation) simulation->upload();
            for (int i=0; i<frames; ++i) frame();
            save_image();
            return;
        }
        glutInit(&argc, argv);
        glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH | GLUT_MULTISAMPLE);
        glutInitWindowSize(window_width, window_height);
        glutCreateWindow("SPH");
        glutDisplayFunc(on_display);
        glutReshapeFunc(on_reshape);
        glutIdleFunc(on_idle);
        glutKeyboardFunc(on_keyboard);
        if (glewInit() != GLEW_OK) throw std::runtime_error("GLEW initialization failed");
        init_opengl(kernel_radius);
        glutMainLoop();
    });
}
