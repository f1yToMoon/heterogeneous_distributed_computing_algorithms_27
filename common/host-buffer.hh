#pragma once

#include "opencl.hh"

// Page-locked host storage for DMA. CPU and OpenCL use the very same inputs.
// The mapped allocation is distinct from the device buffer used by a kernel.
template<class T>
class HostBuffer {
    cl::CommandQueue& queue;
    cl::Buffer storage;
    size_t count;
    T* ptr;
public:
    HostBuffer(OpenCL& cl, size_t n)
        : queue(cl.queue), storage(cl.context, CL_MEM_ALLOC_HOST_PTR, n*sizeof(T)), count(n),
          ptr(static_cast<T*>(queue.enqueueMapBuffer(storage, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE,
                                                     0, n*sizeof(T)))) {}
    HostBuffer(const HostBuffer&) = delete;
    HostBuffer(HostBuffer&&) = default;
    ~HostBuffer() {
        if (storage()) clEnqueueUnmapMemObject(queue(), storage(), ptr, 0, nullptr, nullptr);
    }

    size_t size() const { return count; }
    T* begin() { return ptr; }
    const T* begin() const { return ptr; }
    T* end() { return ptr + count; }
    const T* end() const { return ptr + count; }
    T& operator[](size_t i) { return ptr[i]; }
    T operator[](size_t i) const { return ptr[i]; }
};
