#include "profile.hh"
#include "linear-algebra.hh"

constexpr char source[] = R"CLC(
kernel void vector_times_vector(global const float* a, global const float* b,
                                global float* result) {
    const int i = get_global_id(0);
    result[i] = a[i] * b[i];
}

// Each work-group reads one row in contiguous strips and reduces its dot product.
kernel void matrix_times_vector(global const float* a, global const float* b,
                                global float* result, int n) {
    int row = get_group_id(0), lane = get_local_id(0);
    local float sums[256];
    float sum = 0;
    for (int j = lane; j < n; j += 256)
        sum = fma(a[row*n + j], b[j], sum);
    sums[lane] = sum;
    for (int stride = 128; stride; stride /= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < stride) sums[lane] += sums[lane + stride];
    }
    if (lane == 0) result[row] = sums[0];
}

#define TILE 16
kernel void matrix_times_matrix(global const float* a, global const float* b,
                                global float* result, int n) {
    int col = get_global_id(0), row = get_global_id(1);
    int x = get_local_id(0), y = get_local_id(1);
    local float left[TILE][TILE], right[TILE][TILE];
    float sum = 0;
    for (int k = 0; k < n; k += TILE) {
        left[y][x] = row < n && k+x < n ? a[row*n + k+x] : 0;
        right[y][x] = col < n && k+y < n ? b[(k+y)*n + col] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < TILE; ++j)
            sum = fma(left[y][j], right[j][x], sum);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < n && col < n) result[row*n + col] = sum;
}
)CLC";

template<class A, class B, class C, class Multiply, class Verify>
void product(OpenCL& gpu, const char* name, const A& a, const B& b, C result, C expected,
             Multiply multiply, Verify verify, cl::NDRange global, cl::NDRange local, int n = 0) {
    const auto na = a.size()*sizeof(float), nb = b.size()*sizeof(float);
    const auto nc = result.size()*sizeof(float);
    cl::Buffer da(gpu.context, CL_MEM_READ_ONLY, na);
    cl::Buffer db(gpu.context, CL_MEM_READ_ONLY, nb);
    cl::Buffer dc(gpu.context, CL_MEM_WRITE_ONLY, nc);
    std::string kernel_name(name);
    std::replace(kernel_name.begin(), kernel_name.end(), '-', '_');
    cl::Kernel kernel(gpu.program, kernel_name.c_str());
    kernel.setArg(0, da);
    kernel.setArg(1, db);
    kernel.setArg(2, dc);
    if (n) kernel.setArg(3, n);
    auto& q = gpu.queue;
    profile(name, na+nb+nc, q,
        [&] { multiply(a, b, expected); },
        [&] {
            q.enqueueWriteBuffer(da, CL_FALSE, 0, na, std::begin(a));
            q.enqueueWriteBuffer(db, CL_FALSE, 0, nb, std::begin(b));
        },
        [&] { q.enqueueNDRangeKernel(kernel, cl::NullRange, global, local); },
        [&] { q.enqueueReadBuffer(dc, CL_TRUE, 0, nc, std::begin(result)); },
        [&] { verify(expected, result); });
}

int main(int argc, char** argv) {
    return run([&] {
        if (argc != 1 && argc != 4)
            throw std::invalid_argument("Usage: super-boring-task [vector_size mv_size mm_size]");
        int nv = argc == 4 ? positive_int(argv[1], 1<<28) : 1024*1024*10;
        int mv = argc == 4 ? positive_int(argv[2], 32768) : 10240;
        int mm = argc == 4 ? positive_int(argv[3], 32768) : 1024;
        OpenCL gpu(source);
        print_column_names();
        product(gpu, "vector-times-vector", random_vector<float>(gpu,nv), random_vector<float>(gpu,nv),
                Vector<float>(gpu,nv), Vector<float>(gpu,nv),
                vector_times_vector<float>, [](auto& a, auto& b) { verify_vector(a,b); },
                cl::NDRange(nv), cl::NullRange);
        product(gpu, "matrix-times-vector", random_matrix<float>(gpu,mv,mv), random_vector<float>(gpu,mv),
                Vector<float>(gpu,mv), Vector<float>(gpu,mv),
                matrix_times_vector<float>, [mv](auto& a, auto& b) { verify_vector(a,b,std::min(0.1f,mv*1e-5f)); },
                cl::NDRange(mv*256), cl::NDRange(256), mv);
        auto padded = round_up(mm,16);
        product(gpu, "matrix-times-matrix", random_matrix<float>(gpu,mm,mm), random_matrix<float>(gpu,mm,mm),
                Matrix<float>(gpu,mm,mm), Matrix<float>(gpu,mm,mm),
                matrix_times_matrix<float>, [](auto& a, auto& b) { verify_matrix(a,b); },
                cl::NDRange(padded,padded), cl::NDRange(16,16), mm);
    });
}
