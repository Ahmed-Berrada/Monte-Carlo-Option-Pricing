// GPU entry points. layout.h and core.h are prepended by mcpricer/engine/compile.py.

extern "C" __global__ void mc_kernel(const int* ip, const double* gp, const int* sflag, const int* sobs,
                                     const double* sp, const unsigned int* dirs, long long n_samples,
                                     long long n_threads, long long path_offset, unsigned int seed_lo,
                                     unsigned int seed_hi, double* out, double* aux) {
    long long thread = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (thread >= n_threads) return;
    run_thread(ip, gp, sflag, sobs, sp, dirs, n_samples, thread, n_threads, path_offset, seed_lo, seed_hi, out,
               aux);
}

// One thread per path: writes the underlying level at every observation step and the path's discounted payoff.
extern "C" __global__ void mc_store(const int* ip, const double* gp, const int* sflag, const int* sobs,
                                    const double* sp, const unsigned int* dirs, long long n_samples,
                                    long long path_offset, unsigned int seed_lo, unsigned int seed_hi,
                                    double* store, double* payoff) {
    long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_samples) return;
    store_path(ip, gp, sflag, sobs, sp, dirs, p, path_offset, seed_lo, seed_hi, store, payoff);
}
