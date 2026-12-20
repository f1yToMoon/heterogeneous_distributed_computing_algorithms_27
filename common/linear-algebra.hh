#ifndef LINEAR_ALGEBRA_HH
#define LINEAR_ALGEBRA_HH

#include <cmath>
#include <sstream>
#include <stdexcept>
#include <ostream>
#include <random>
#include "host-buffer.hh"

template <class T>
class Vector: public HostBuffer<T> {
public:
    using HostBuffer<T>::HostBuffer;
    using value_type = T;
    inline value_type& operator()(int i) { return this->operator[](i); }
    inline value_type operator()(int i) const { return this->operator[](i); }
    inline friend std::ostream&
    operator<<(std::ostream& out, const Vector& rhs) {
        const int n = rhs.size();
        for (int i=0; i<n; ++i) { out << rhs(i) << ' '; }
        return out;
    }

};

template <class T>
class Matrix: public HostBuffer<T> {
private:
    int _nrows = 0, _ncols = 0;
public:
    using value_type = T;

    inline explicit Matrix(OpenCL& gpu, int m, int n):
    HostBuffer<T>(gpu,m*n), _nrows(m), _ncols(n) {}

    inline value_type&
    operator()(int i, int j) {
        return this->operator[](i*cols() + j);
    }

    inline value_type
    operator()(int i, int j) const {
        return this->operator[](i*cols() + j);
    }

    inline int rows() const { return this->_nrows; }
    inline int cols() const { return this->_ncols; }

    inline friend std::ostream&
    operator<<(std::ostream& out, const Matrix& rhs) {
        const int n1 = rhs.rows(), n2 = rhs.cols();
        for (int i=0; i<n1; ++i) {
            for (int j=0; j<n2; ++j) {
                out << rhs(i,j) << ' ';
            }
            out << '\n';
        }
        return out;
    }

};

inline std::default_random_engine& input_generator() {
    static std::default_random_engine generator(42);
    return generator;
}

template <class T> Vector<T>
random_vector(OpenCL& gpu, int n) {
    auto& prng = input_generator();
    Vector<T> v(gpu,n);
    std::uniform_real_distribution<T> dist(T{0}, T{1});
    for (int i=0; i<n; ++i) { v(i) = dist(prng); }
    return v;
}

template <class T> Matrix<T>
random_matrix(OpenCL& gpu, int n1, int n2) {
    auto& prng = input_generator();
    std::uniform_real_distribution<T> dist(T{0}, T{1});
    Matrix<T> m(gpu,n1,n2);
    for (int i=0; i<n1; ++i) {
        for (int j=0; j<n2; ++j) {
            m(i,j) = dist(prng);
        }
    }
    return m;
}

template <class T>
void
vector_times_vector(const Vector<T>& a, const Vector<T>& b, Vector<T>& result) {
    const int n = result.size();
    #pragma omp simd
    for (int i=0; i<n; ++i) {
        result(i) = a(i) * b(i);
    }
}

template <class T>
void
matrix_times_vector(const Matrix<T>& a, const Vector<T>& b, Vector<T>& result) {
    const int nrows = a.rows(), ncols = a.cols();
    #pragma omp parallel for
    for (int i=0; i<nrows; ++i) {
        T sum = 0;
        #pragma omp simd reduction(+:sum)
        for (int j=0; j<ncols; ++j) {
            sum += a(i,j)*b(j);
        }
        result(i) = sum;
    }
}

template <class T>
void
matrix_times_matrix(const Matrix<T>& a, const Matrix<T>& b, Matrix<T>& result) {
    const int nrows = a.rows(), ncols = b.cols(), nmiddle = b.rows();
    // A row belongs to one thread. Vectorise over contiguous columns, keeping
    // the same order of fused multiply-adds as the tiled OpenCL kernel.
    #pragma omp parallel for
    for (int i=0; i<nrows; ++i) {
        for (int j=0; j<ncols; ++j) result(i,j) = 0;
        for (int k=0; k<nmiddle; ++k) {
            #pragma omp simd
            for (int j=0; j<ncols; ++j)
                result(i,j) = std::fma(a(i,k), b(k,j), result(i,j));
        }
    }
}

template <class T> void
verify_vector(const Vector<T>& expected, const Vector<T>& actual, T eps=T{1e-6}) {
    if (expected.size() != actual.size()) throw std::runtime_error("Vector size mismatch");
    for (size_t i=0; i<expected.size(); ++i) {
        if (!(std::abs(expected(i) - actual(i)) <= eps)) {
            std::ostringstream msg;
            msg << "Bad vector element " << i << ": expected " << expected(i)
                << ", got " << actual(i);
            throw std::runtime_error(msg.str());
        }
    }
}

template <class T> void
verify_matrix(const Matrix<T>& expected, const Matrix<T>& actual, T eps=T{1e-6}) {
    if (expected.rows() != actual.rows() || expected.cols() != actual.cols())
        throw std::runtime_error("Matrix size mismatch");
    for (int i=0; i<expected.rows(); ++i) {
        for (int j=0; j<expected.cols(); ++j) {
            if (!(std::abs(expected(i,j) - actual(i,j)) <= eps)) {
                std::ostringstream msg;
                msg << "Bad matrix element " << i << "," << j << ": expected "
                    << expected(i,j) << ", got " << actual(i,j);
                throw std::runtime_error(msg.str());
            }
        }
    }
}

#endif
