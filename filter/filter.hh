#ifndef FILTER_HH
#define FILTER_HH

#include <random>
#include <vector>

template <class T, class Pred>
void filter(const std::vector<T>& input, std::vector<T>& result, Pred pred) {
    for (const T& x : input) {
        if (pred(x)) { result.push_back(x); }
    }
}

template <class T> std::vector<T>
random_std_vector(int n) {
    std::default_random_engine prng(42);
    std::vector<T> v(n);
    std::uniform_real_distribution<T> dist(T{-1}, T{1});
    for (int i=0; i<n; ++i) { v[i] = dist(prng); }
    return v;
}

#endif // vim:filetype=cpp
