// The simulation core: one source, two compilers.
//
// NVRTC compiles this file for the GPU (kernel.cu) and a host C++ compiler compiles it for the CPU (host.cpp).
// Both builds draw the same random numbers for the same (seed, path, step), so they can be compared path by path.
//
// Everything a path needs arrives in flat arrays laid out by mcpricer/engine/layout.py, which also generates the
// IP_*, PP_*, enum and offset constants used below (layout.h, prepended at compile time).

#ifdef __CUDACC__
#define MC_FN __device__ __forceinline__
#else
#include <math.h>
#define MC_FN static inline
#endif

#ifndef MC_REAL
#define MC_REAL double
#endif

typedef MC_REAL real;
typedef unsigned int u32;
typedef unsigned long long u64;

#define MC_MAX_ASSETS 8
#define R(x) ((real)(x))

// ---------------------------------------------------------------------------------------------------------------
// Philox4x32-10 (Salmon, Moraes, Dror, Shaw 2011): a counter-based generator. The output is a pure function of
// (counter, key), so a path's draws do not depend on which thread, device or batch simulates it.
// ---------------------------------------------------------------------------------------------------------------

MC_FN void philox4x32_10(u32 c0, u32 c1, u32 c2, u32 c3, u32 k0, u32 k1, u32* out) {
    for (int round = 0; round < 10; ++round) {
        u64 p0 = (u64)0xD2511F53u * c0;
        u64 p1 = (u64)0xCD9E8D57u * c2;
        u32 n0 = (u32)(p1 >> 32) ^ c1 ^ k0;
        u32 n1 = (u32)p1;
        u32 n2 = (u32)(p0 >> 32) ^ c3 ^ k1;
        u32 n3 = (u32)p0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

// Two uniforms in (0, 1) with 53 random bits each, from one Philox block.
MC_FN void uniform_pair(const u32* w, double* u1, double* u2) {
    const double scale = 1.0 / 9007199254740992.0;  // 2^-53
    *u1 = ((double)(((u64)w[0] << 21) | (w[1] >> 11)) + 0.5) * scale;
    *u2 = ((double)(((u64)w[2] << 21) | (w[3] >> 11)) + 0.5) * scale;
}

MC_FN double norm_cdf(double x) { return 0.5 * erfc(-x * 0.70710678118654752440); }

// Inverse normal CDF: Acklam's rational approximation (relative error 1.15e-9) followed by one Halley step,
// which brings it to double precision. Used for quasi-random points, where each uniform must map to one normal.
MC_FN double norm_ppf(double p) {
    double x;
    if (p < 0.02425) {
        double q = sqrt(-2.0 * log(p));
        x = (((((-7.784894002430293e-03 * q - 3.223964580411365e-01) * q - 2.400758277161838e+00) * q -
               2.549732539343734e+00) * q + 4.374664141464968e+00) * q + 2.938163982698783e+00) /
            ((((7.784695709041462e-03 * q + 3.224671290700398e-01) * q + 2.445134137142996e+00) * q +
              3.754408661907416e+00) * q + 1.0);
    } else if (p <= 1.0 - 0.02425) {
        double q = p - 0.5;
        double r = q * q;
        x = (((((-3.969683028665376e+01 * r + 2.209460984245205e+02) * r - 2.759285104469687e+02) * r +
               1.383577518672690e+02) * r - 3.066479806614716e+01) * r + 2.506628277459239e+00) * q /
            (((((-5.447609879822406e+01 * r + 1.615858368580409e+02) * r - 1.556989798598866e+02) * r +
               6.680131188771972e+01) * r - 1.328068155288572e+01) * r + 1.0);
    } else {
        double q = sqrt(-2.0 * log(1.0 - p));
        x = -(((((-7.784894002430293e-03 * q - 3.223964580411365e-01) * q - 2.400758277161838e+00) * q -
                2.549732539343734e+00) * q + 4.374664141464968e+00) * q + 2.938163982698783e+00) /
            ((((7.784695709041462e-03 * q + 3.224671290700398e-01) * q + 2.445134137142996e+00) * q +
              3.754408661907416e+00) * q + 1.0);
    }
    double e = norm_cdf(x) - p;
    double u = e * 2.50662827463100050242 * exp(0.5 * x * x);
    return x - u / (1.0 + 0.5 * x * u);
}

// ---------------------------------------------------------------------------------------------------------------
// Sobol points with Owen scrambling done by hashing (Laine and Karras 2011, Burley 2020).
// `dirs` holds 32 direction numbers per dimension. Scrambling with a different seed gives an independent
// randomisation of the same low-discrepancy point set, which is what makes an error estimate possible.
// ---------------------------------------------------------------------------------------------------------------

MC_FN u32 reverse_bits(u32 x) {
    x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
    x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
    x = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
    x = ((x >> 8) & 0x00FF00FFu) | ((x & 0x00FF00FFu) << 8);
    return (x >> 16) | (x << 16);
}

MC_FN u32 laine_karras(u32 x, u32 seed) {
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}

MC_FN u32 owen_scramble(u32 x, u32 seed) { return reverse_bits(laine_karras(reverse_bits(x), seed)); }

MC_FN u32 hash_combine(u32 seed, u32 v) { return seed ^ (v + 0x9E3779B9u + (seed << 6) + (seed >> 2)); }

MC_FN u32 sobol_u32(u32 index, const u32* dirs) {
    u32 x = 0;
    for (int bit = 0; index != 0; ++bit, index >>= 1) {
        if (index & 1u) x ^= dirs[bit];
    }
    return x;
}

// ---------------------------------------------------------------------------------------------------------------
// Draws for one step of one path.
// ---------------------------------------------------------------------------------------------------------------

struct Rng {
    u64 path;        // sample index: the Philox counter, or the Sobol point index
    u32 k0, k1;      // seed
    int mode;        // RNG_PHILOX or RNG_SOBOL
    const u32* dirs; // Sobol direction numbers, 32 per dimension
    int draws_per_step;
};

// Fills z[0..nd) with independent standard normals for `step`, times `sign` (-1 for the antithetic path).
MC_FN void draw_normals(const Rng* rng, int step, int nd, real sign, real* z) {
    if (rng->mode == RNG_SOBOL) {
        u32 index = owen_scramble((u32)rng->path, hash_combine(rng->k0, 0x51ED270Bu));
        for (int k = 0; k < nd; ++k) {
            u32 dim = (u32)(step * rng->draws_per_step + k);
            u32 x = sobol_u32(index, rng->dirs + 32 * dim);
            x = owen_scramble(x, hash_combine(hash_combine(rng->k0, rng->k1), dim));
            double u = ((double)x + 0.5) * (1.0 / 4294967296.0);
            z[k] = sign * (real)norm_ppf(u);
        }
        return;
    }
    for (int b = 0; 2 * b < nd; ++b) {
        u32 w[4];
        philox4x32_10((u32)rng->path, (u32)(rng->path >> 32), (u32)step, (u32)b, rng->k0, rng->k1, w);
        double u1, u2;
        uniform_pair(w, &u1, &u2);
        // Box-Muller: two normals from two uniforms.
        double radius = sqrt(-2.0 * log(u1));
        double angle = 6.28318530717958647692 * u2;
        z[2 * b] = sign * (real)(radius * cos(angle));
        if (2 * b + 1 < nd) z[2 * b + 1] = sign * (real)(radius * sin(angle));
    }
}

// Normals drawn per step: one per asset, two with Heston (price and variance), plus one when the extremum of a
// lookback is sampled between dates.
MC_FN int draws_per_step(const int* ip) {
    int n = ip[IP_N_ASSETS];
    if (ip[IP_MODEL] == MODEL_HESTON) return 2 * n;
    return n + ((ip[IP_PAYOFF] == PAY_LOOKBACK && ip[IP_BAR_BRIDGE]) ? 1 : 0);
}

// ---------------------------------------------------------------------------------------------------------------
// Models. Each advances the log-prices x[i] over one step.
// ---------------------------------------------------------------------------------------------------------------

// Local volatility at log-moneyness x for asset i at step j: linear interpolation on a uniform grid, flat outside.
MC_FN real local_vol(const int* ip, const double* gp, int i, int j, real x) {
    int nx = ip[IP_LV_NX];
    const double* row = gp + ip[IP_OFF_LV] + ((long long)i * ip[IP_N_STEPS] + j) * nx;
    double pos = ((double)x - gp[GP_LV_X0]) / gp[GP_LV_DX];
    if (pos <= 0.0) return (real)row[0];
    if (pos >= (double)(nx - 1)) return (real)row[nx - 1];
    int k = (int)pos;
    double w = pos - (double)k;
    return (real)(row[k] * (1.0 - w) + row[k + 1] * w);
}

// Heston, quadratic-exponential scheme with martingale correction (Andersen 2008, QE-M, gamma1 = gamma2 = 1/2).
// zv drives the variance, zs the price; zs is independent of zv, the correlation enters through K1 and K2.
MC_FN void heston_qe_step(const double* h, real dt, real carry_dt, real zv, real zs, real* x, real* v) {
    real kappa = R(h[HS_KAPPA]), theta = R(h[HS_THETA]), xi = R(h[HS_XI]), rho = R(h[HS_RHO]);
    real v0 = *v;
    real e = exp(-kappa * dt);
    real m = theta + (v0 - theta) * e;
    real s2 = v0 * xi * xi * e * (R(1) - e) / kappa + theta * xi * xi * (R(1) - e) * (R(1) - e) / (R(2) * kappa);
    real psi = s2 / (m * m);

    real k1 = R(0.5) * dt * (kappa * rho / xi - R(0.5)) - rho / xi;
    real k2 = R(0.5) * dt * (kappa * rho / xi - R(0.5)) + rho / xi;
    real k3 = R(0.5) * dt * (R(1) - rho * rho);
    real k4 = k3;
    real a_big = k2 + R(0.5) * k4;

    real v1;
    real k0 = -rho * kappa * theta * dt / xi;  // without correction; replaced below when the moment exists
    if (psi <= R(1.5)) {
        real inv = R(2) / psi;
        real b2 = inv - R(1) + sqrt(inv) * sqrt(inv - R(1));
        real a = m / (R(1) + b2);
        real root = sqrt(b2) + zv;
        v1 = a * root * root;
        if (a_big * a < R(0.5)) {
            k0 = -a_big * b2 * a / (R(1) - R(2) * a_big * a) + R(0.5) * log(R(1) - R(2) * a_big * a) -
                 (k1 + R(0.5) * k3) * v0;
        }
    } else {
        real p = (psi - R(1)) / (psi + R(1));
        real beta = (R(1) - p) / m;
        real u = (real)norm_cdf((double)zv);
        v1 = u <= p ? R(0) : log((R(1) - p) / (R(1) - u)) / beta;
        if (a_big < beta) {
            k0 = -log(p + beta * (R(1) - p) / (beta - a_big)) - (k1 + R(0.5) * k3) * v0;
        }
    }
    *x += carry_dt + k0 + k1 * v0 + k2 * v1 + sqrt(k3 * v0 + k4 * v1) * zs;
    *v = v1;
}

// ---------------------------------------------------------------------------------------------------------------
// One path of one scenario: returns the discounted payoff in *y and the control variate in *c.
// `aux`, when not null, receives diagnostics for the path (exercise and barrier events).
// `store`, when not null, receives the underlying level at every observation step (used by Longstaff-Schwartz).
// ---------------------------------------------------------------------------------------------------------------

MC_FN void simulate_path(const int* ip, const double* gp, const int* sflag, const int* sobs, const double* sp,
                         const Rng* rng, real sign, double* y, double* c, double* aux, double* store) {
    const int n = ip[IP_N_ASSETS];
    const int n_steps = ip[IP_N_STEPS];
    const int model = ip[IP_MODEL];
    const int agg = ip[IP_AGG];
    const int payoff = ip[IP_PAYOFF];
    const int bar = ip[IP_BAR_TYPE];
    const int bridge = ip[IP_BAR_BRIDGE];
    const int nd = draws_per_step(ip);

    const double* spot = sp + ip[IP_OFF_SPOT];
    const double* ref = sp + ip[IP_OFF_REF];
    const double* weight = sp + ip[IP_OFF_WEIGHT];
    const double* chol = sp + ip[IP_OFF_CHOL];
    const double* mu = sp + ip[IP_OFF_MU];
    const double* sv = sp + ip[IP_OFF_SV];
    const double* hs = sp + ip[IP_OFF_HESTON];
    const double* pp = sp + ip[IP_OFF_PP];
    const double* obs_df = sp + ip[IP_OFF_OBS_DF];
    const double* ac_bar = sp + ip[IP_OFF_AC_BAR];
    const double* cpn_bar = sp + ip[IP_OFF_CPN_BAR];
    const double* cpn = sp + ip[IP_OFF_CPN];

    real x[MC_MAX_ASSETS], v[MC_MAX_ASSETS], z[2 * MC_MAX_ASSETS], w[MC_MAX_ASSETS];
    real level0 = R(0);
    for (int i = 0; i < n; ++i) {
        x[i] = log(R(spot[i]));
        v[i] = model == MODEL_HESTON ? R(hs[i * HS_SIZE + HS_V0]) : R(0);
    }

    // Underlying level of the product: one asset, a weighted basket, or the worst or best performer.
    #define MC_LEVEL(out)                                                    \
        {                                                                    \
            real acc_ = agg == AGG_WORST ? R(1e30) : R(0);                  \
            if (agg == AGG_BEST) acc_ = R(-1e30);                           \
            for (int i_ = 0; i_ < n; ++i_) {                                 \
                real perf_ = exp(x[i_]) / R(ref[i_]);                        \
                if (agg == AGG_BASKET) acc_ += R(weight[i_]) * perf_;        \
                else if (agg == AGG_WORST) acc_ = fmin(acc_, perf_);         \
                else if (agg == AGG_BEST) acc_ = fmax(acc_, perf_);          \
                else acc_ = perf_;                                           \
            }                                                                \
            out = acc_;                                                      \
        }
    MC_LEVEL(level0);

    const real barrier = R(pp[PP_BARRIER]);
    const real ki_barrier = R(pp[PP_KI_BARRIER]);
    const int up = (bar == BAR_UP_OUT || bar == BAR_UP_IN);

    real level = level0;
    real sum_a = R(0), sum_l = R(0);
    int n_avg = 0;
    real run_max = ip[IP_INCLUDE_START] ? level0 : R(-1e30);
    real run_min = ip[IP_INCLUDE_START] ? level0 : R(1e30);
    real survive = R(1);  // probability that the barrier has not been touched so far
    if (bar != BAR_NONE && ip[IP_INCLUDE_START]) {
        if (up ? level0 >= barrier : level0 <= barrier) survive = R(0);
    }
    int alive = 1;        // autocall: not yet redeemed
    real pv = R(0);       // autocall: discounted cash flows paid so far
    real missed = R(0);   // autocall: coupons missed so far (paid later when the note has memory)
    int ki = 0;
    int called_at = -1;

    for (int j = 0; j < n_steps; ++j) {
        const real dt = R(gp[ip[IP_OFF_DT] + j]);
        draw_normals(rng, j, nd, sign, z);
        for (int i = 0; i < n; ++i) {
            real acc = R(0);
            for (int k = 0; k <= i; ++k) acc += R(chol[i * n + k]) * z[k];
            w[i] = acc;
        }
        const real prev = level;
        real step_var = R(0);
        if (model == MODEL_BS) {
            for (int i = 0; i < n; ++i) x[i] += R(mu[i * n_steps + j]) + R(sv[i * n_steps + j]) * w[i];
            step_var = R(sv[j]) * R(sv[j]);
        } else if (model == MODEL_LV) {
            const real sqdt = sqrt(dt);
            for (int i = 0; i < n; ++i) {
                real sig = local_vol(ip, gp, i, j, x[i] - R(gp[GP_LV_LOGREF + i])) + R(pp[PP_VOL_SHIFT]);
                if (sig < R(1e-4)) sig = R(1e-4);
                x[i] += R(mu[i * n_steps + j]) - R(0.5) * sig * sig * dt + sig * sqdt * w[i];
            }
        } else {
            for (int i = 0; i < n; ++i) {
                heston_qe_step(hs + i * HS_SIZE, dt, R(mu[i * n_steps + j]), z[n + i], w[i], &x[i], &v[i]);
            }
        }
        MC_LEVEL(level);

        const int flag = sflag[j];
        if (flag & SF_MONITOR) {
            if (bar != BAR_NONE) {
                if (up ? level >= barrier : level <= barrier) {
                    survive = R(0);
                } else if (bridge && survive > R(0)) {
                    // Probability that a Brownian bridge between two levels on the same side touched the barrier.
                    real touch = exp(R(-2) * log(barrier / prev) * log(barrier / level) / step_var);
                    survive *= R(1) - touch;
                }
            }
            if (payoff == PAY_LOOKBACK && bridge) {
                // Exact extremum of the Brownian bridge between the two levels, from one extra uniform:
                // only one of the two extrema enters a payoff, so their joint law is not needed.
                real a = log(prev), b = log(level);
                real u = (real)norm_cdf((double)z[n]);
                real spread = sqrt((b - a) * (b - a) - R(2) * step_var * log(u));
                run_max = fmax(run_max, exp(R(0.5) * (a + b + spread)));
                run_min = fmin(run_min, exp(R(0.5) * (a + b - spread)));
            } else {
                run_max = fmax(run_max, level);
                run_min = fmin(run_min, level);
            }
            if (level <= ki_barrier) ki = 1;
        }
        if (flag & SF_AVERAGE) {
            sum_a += level;
            sum_l += log(level);
            ++n_avg;
        }
        const int k = sobs[j];
        if (k >= 0) {
            if (store) store[k] = (double)level;
            if (payoff == PAY_AUTOCALL && alive) {
                if (level >= R(cpn_bar[k])) {
                    pv += R(obs_df[k]) * R(cpn[k]) * (R(1) + (ip[IP_AC_MEMORY] ? missed : R(0)));
                    missed = R(0);
                } else {
                    missed += R(1);
                }
                if (level >= R(ac_bar[k])) {
                    pv += R(obs_df[k]);
                    alive = 0;
                    called_at = k;
                }
            }
        }
    }

    const real strike = R(pp[PP_STRIKE]);
    const real cp = R(pp[PP_CP]);
    const real df = R(pp[PP_DF_FINAL]);
    real value = R(0);
    real control = R(0);
    real itm = R(0);

    if (payoff == PAY_VANILLA || payoff == PAY_DIGITAL || payoff == PAY_FORWARD) {
        real base;
        if (payoff == PAY_FORWARD) base = level - strike;
        else if (payoff == PAY_DIGITAL) base = cp * (level - strike) > R(0) ? R(pp[PP_CASH]) : R(0);
        else base = fmax(cp * (level - strike), R(0));
        itm = cp * (level - strike) > R(0) ? R(1) : R(0);
        if (bar == BAR_NONE) value = base;
        else if (bar == BAR_UP_OUT || bar == BAR_DOWN_OUT) value = base * survive + R(pp[PP_REBATE]) * (R(1) - survive);
        else value = base * (R(1) - survive) + R(pp[PP_REBATE]) * survive;
        value *= df;
    } else if (payoff == PAY_ASIAN) {
        real arith = sum_a / R(n_avg);
        real geo = exp(sum_l / R(n_avg));
        real avg = ip[IP_ASIAN_GEO] ? geo : arith;
        value = df * fmax(cp * (avg - strike), R(0));
        itm = cp * (avg - strike) > R(0) ? R(1) : R(0);
        if (ip[IP_CONTROL] == CTRL_GEO_ASIAN) control = df * fmax(cp * (geo - strike), R(0));
    } else if (payoff == PAY_LOOKBACK) {
        if (ip[IP_LOOKBACK_FLOATING]) value = cp > R(0) ? level - run_min : run_max - level;
        else value = cp > R(0) ? fmax(run_max - strike, R(0)) : fmax(strike - run_min, R(0));
        value *= df;
        itm = value > R(0) ? R(1) : R(0);
    } else if (payoff == PAY_AUTOCALL) {
        if (alive) {
            const int knocked = ip[IP_AC_KI_MONITORED] ? ki : (level <= ki_barrier);
            real redemption = (knocked && level < strike) ? level / strike : R(1);
            pv += df * redemption;
            ki = knocked && level < strike;
        } else {
            ki = 0;
        }
        value = pv;
    }
    if (ip[IP_CONTROL] == CTRL_UNDERLYING) control = df * level;

    *y = (double)(value * R(pp[PP_NOTIONAL]));
    *c = (double)(control * R(pp[PP_NOTIONAL]));
    if (aux) {
        if (payoff == PAY_AUTOCALL) {
            const int n_obs = ip[IP_N_OBS];
            for (int k = 0; k < n_obs; ++k) aux[k] += (called_at == k) ? 1.0 : 0.0;
            aux[n_obs] += ki ? 1.0 : 0.0;
        } else {
            aux[0] += (double)itm;
            aux[1] += (double)(R(1) - survive);
        }
    }
    #undef MC_LEVEL
}

// One sample: the path, or the mean of the path and its antithetic mirror.
MC_FN void simulate_sample(const int* ip, const double* gp, const int* sflag, const int* sobs, const double* sp,
                           const Rng* rng, double* y, double* c, double* aux) {
    simulate_path(ip, gp, sflag, sobs, sp, rng, R(1), y, c, aux, 0);
    if (ip[IP_ANTITHETIC]) {
        double y2, c2;
        simulate_path(ip, gp, sflag, sobs, sp, rng, R(-1), &y2, &c2, aux, 0);
        *y = 0.5 * (*y + y2);
        *c = 0.5 * (*c + c2);
    }
}

// All samples owned by one logical thread: sample indices t, t + T, t + 2T, ... below n_samples.
// For every scenario s it accumulates in out[t][s][0..OUT_SIZE): sum y, sum y^2, sum y*y_base, sum c, sum c^2,
// sum y*c, sum y*y_previous. The cross terms are what give finite differences their standard error.
MC_FN void run_thread(const int* ip, const double* gp, const int* sflag, const int* sobs, const double* sp,
                      const u32* dirs, long long n_samples, long long thread, long long n_threads,
                      long long path_offset, u32 seed_lo, u32 seed_hi, double* out, double* aux) {
    const int n_scen = ip[IP_N_SCEN];
    const int stride = ip[IP_SP_STRIDE];
    const int n_aux = ip[IP_N_AUX];
    double* acc = out + thread * n_scen * OUT_SIZE;
    double* aux_t = aux + thread * n_aux;
    Rng rng;
    rng.k0 = seed_lo;
    rng.k1 = seed_hi;
    rng.mode = ip[IP_RNG];
    rng.dirs = dirs;
    rng.draws_per_step = draws_per_step(ip);
    for (long long p = thread; p < n_samples; p += n_threads) {
        rng.path = (u64)(path_offset + p);
        double y0 = 0.0, y_prev = 0.0;
        for (int s = 0; s < n_scen; ++s) {
            double y, c;
            simulate_sample(ip, gp, sflag, sobs, sp + (long long)s * stride, &rng, &y, &c, s == 0 ? aux_t : 0);
            if (s == 0) y0 = y;
            double* a = acc + s * OUT_SIZE;
            a[0] += y;
            a[1] += y * y;
            a[2] += y * y0;
            a[6] += y * y_prev;
            a[3] += c;
            a[4] += c * c;
            a[5] += y * c;
            y_prev = y;
        }
    }
}

// One stored path of the base scenario: observation levels in store[p][0..n_obs) and the payoff in payoff[p].
MC_FN void store_path(const int* ip, const double* gp, const int* sflag, const int* sobs, const double* sp,
                      const u32* dirs, long long p, long long path_offset, u32 seed_lo, u32 seed_hi,
                      double* store, double* payoff) {
    Rng rng;
    rng.path = (u64)(path_offset + p);
    rng.k0 = seed_lo;
    rng.k1 = seed_hi;
    rng.mode = ip[IP_RNG];
    rng.dirs = dirs;
    rng.draws_per_step = draws_per_step(ip);
    double y, c;
    simulate_path(ip, gp, sflag, sobs, sp, &rng, R(1), &y, &c, 0, store + p * ip[IP_N_OBS]);
    payoff[p] = y;
}
