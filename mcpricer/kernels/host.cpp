// CPU entry points: the same core, run on OS threads. layout.h and core.h are prepended by compile.py.

#include <thread>
#include <vector>

#if defined(_WIN32)
#define MC_EXPORT extern "C" __declspec(dllexport)
#else
#define MC_EXPORT extern "C" __attribute__((visibility("default")))
#endif

MC_EXPORT void mc_run(const int* ip, const double* gp, const int* sflag, const int* sobs, const double* sp,
                      const unsigned int* dirs, long long n_samples, long long n_threads, long long path_offset,
                      unsigned int seed_lo, unsigned int seed_hi, double* out, double* aux, int os_threads) {
    if (os_threads < 1) os_threads = 1;
    std::vector<std::thread> workers;
    for (int worker = 0; worker < os_threads; ++worker) {
        workers.emplace_back([=] {
            for (long long thread = worker; thread < n_threads; thread += os_threads) {
                run_thread(ip, gp, sflag, sobs, sp, dirs, n_samples, thread, n_threads, path_offset, seed_lo,
                           seed_hi, out, aux);
            }
        });
    }
    for (auto& w : workers) w.join();
}

MC_EXPORT void mc_store(const int* ip, const double* gp, const int* sflag, const int* sobs, const double* sp,
                        const unsigned int* dirs, long long n_samples, long long path_offset,
                        unsigned int seed_lo, unsigned int seed_hi, double* store, double* payoff,
                        int os_threads) {
    if (os_threads < 1) os_threads = 1;
    std::vector<std::thread> workers;
    for (int worker = 0; worker < os_threads; ++worker) {
        workers.emplace_back([=] {
            for (long long p = worker; p < n_samples; p += os_threads) {
                store_path(ip, gp, sflag, sobs, sp, dirs, p, path_offset, seed_lo, seed_hi, store, payoff);
            }
        });
    }
    for (auto& w : workers) w.join();
}

// Exposed so the tests can check the building blocks against published values.
MC_EXPORT void mc_philox(unsigned int c0, unsigned int c1, unsigned int c2, unsigned int c3, unsigned int k0,
                         unsigned int k1, unsigned int* out) {
    philox4x32_10(c0, c1, c2, c3, k0, k1, out);
}

MC_EXPORT double mc_norm_ppf(double p) { return norm_ppf(p); }

MC_EXPORT void mc_normals(unsigned long long path, int step, int nd, int mode, unsigned int k0, unsigned int k1,
                          const unsigned int* dirs, int draws_per_step, double* z) {
    Rng rng;
    rng.path = path;
    rng.k0 = k0;
    rng.k1 = k1;
    rng.mode = mode;
    rng.dirs = dirs;
    rng.draws_per_step = draws_per_step;
    real buffer[2 * MC_MAX_ASSETS];
    draw_normals(&rng, step, nd, R(1), buffer);
    for (int k = 0; k < nd; ++k) z[k] = (double)buffer[k];
}
