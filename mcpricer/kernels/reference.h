// The references of the browser build: the closed forms of mcpricer/analytic.py and mcpricer/heston.py, for flat
// rates, dividend yields and volatilities. They use none of the simulation code, and tests/test_web.py holds each
// of them to its Python original. A NaN means "no reference for these parameters".

#include <complex>
#include <vector>

namespace reference {

const double PI = 3.14159265358979323846;

static double cdf(double x) { return 0.5 * erfc(-x / sqrt(2.0)); }

struct Flat {
    double spot, rate, dividend, vol;
};

// Black's formula on a forward. cp is +1 for a call, -1 for a put.
static double black(double forward, double strike, double variance, double discount, double cp) {
    if (variance <= 0.0) return discount * fmax(cp * (forward - strike), 0.0);
    double root = sqrt(variance);
    double d1 = (log(forward / strike) + 0.5 * variance) / root;
    return discount * cp * (forward * cdf(cp * d1) - strike * cdf(cp * (d1 - root)));
}

static double european(const Flat& m, double strike, double t, double cp) {
    double discount = exp(-m.rate * t);
    return black(m.spot * exp(-m.dividend * t) / discount, strike, m.vol * m.vol * t, discount, cp);
}

static double digital(const Flat& m, double strike, double t, double cp, double cash) {
    double variance = m.vol * m.vol * t;
    double forward = m.spot * exp((m.rate - m.dividend) * t);
    double d2 = (log(forward / strike) - 0.5 * variance) / sqrt(variance);
    return cash * exp(-m.rate * t) * cdf(cp * d2);
}

// Option on the geometric average at `times`: the average of a geometric Brownian motion is lognormal.
static double geometric_asian(const Flat& m, double strike, const std::vector<double>& times, double pay, double cp) {
    double count = (double)times.size();
    double mean = 0.0, variance = 0.0;
    for (double a : times) {
        mean += (m.rate - m.dividend - 0.5 * m.vol * m.vol) * a;
        for (double b : times) variance += m.vol * m.vol * fmin(a, b);
    }
    mean = log(m.spot) + mean / count;
    variance /= count * count;
    return black(exp(mean + 0.5 * variance), strike, variance, exp(-m.rate * pay), cp);
}

// Continuously monitored single barrier (Reiner and Rubinstein 1991), rebate paid at maturity.
static double barrier(const Flat& m, double strike, double t, double level, bool up, bool knock_in, double cp,
                      double rebate) {
    double vanilla = european(m, strike, t, cp);
    double discount = exp(-m.rate * t);
    if (up ? m.spot >= level : m.spot <= level) return knock_in ? vanilla : rebate * discount;
    double root = m.vol * sqrt(t);
    double mu = (m.rate - m.dividend - 0.5 * m.vol * m.vol) / (m.vol * m.vol);
    double eta = up ? -1.0 : 1.0;
    double forward = m.spot * exp(-m.dividend * t);
    double ratio = level / m.spot;
    double drift = (1.0 + mu) * root;
    double x1 = log(m.spot / strike) / root + drift;
    double x2 = log(m.spot / level) / root + drift;
    double y1 = log(level * level / (m.spot * strike)) / root + drift;
    double y2 = log(level / m.spot) / root + drift;
    double power = pow(ratio, 2.0 * mu), power2 = pow(ratio, 2.0 * (mu + 1.0));

    double a = cp * (forward * cdf(cp * x1) - strike * discount * cdf(cp * (x1 - root)));
    double b = cp * (forward * cdf(cp * x2) - strike * discount * cdf(cp * (x2 - root)));
    double c = cp * (forward * power2 * cdf(eta * y1) - strike * discount * power * cdf(eta * (y1 - root)));
    double d = cp * (forward * power2 * cdf(eta * y2) - strike * discount * power * cdf(eta * (y2 - root)));
    double untouched = discount * (cdf(eta * (x2 - root)) - power * cdf(eta * (y2 - root)));

    bool above = strike > level;
    double in;
    if (cp > 0) in = up ? (above ? a : b - c + d) : (above ? c : a - b + d);
    else in = up ? (above ? a - b + d : c) : (above ? b - c + d : a);
    return knock_in ? in + rebate * untouched : vanilla - in + rebate * (discount - untouched);
}

// Continuously monitored lookback that starts at the spot: floating strike (Goldman, Sosin and Gatto 1979) or
// fixed strike (Conze and Viswanathan 1991).
static double lookback(const Flat& m, double t, double cp, bool floating, double strike) {
    double b = m.rate - m.dividend;
    if (fabs(b) <= 1e-9) return NAN;
    double root = m.vol * sqrt(t);
    double discount = exp(-m.rate * t), carry = exp(-m.dividend * t), growth = exp(b * t);
    double k = m.vol * m.vol / (2.0 * b);
    double shift = 2.0 * b * sqrt(t) / m.vol;
    double level = floating ? m.spot : (cp > 0 ? fmax(strike, m.spot) : fmin(strike, m.spot));
    double d1 = (log(m.spot / level) + (b + 0.5 * m.vol * m.vol) * t) / root;
    double s = m.spot;
    if (floating) {
        if (cp > 0)
            return s * carry * cdf(d1) - s * discount * cdf(d1 - root) +
                   s * discount * k * (cdf(-d1 + shift) - growth * cdf(-d1));
        return s * discount * cdf(-d1 + root) - s * carry * cdf(-d1) +
               s * discount * k * (-cdf(d1 - shift) + growth * cdf(d1));
    }
    double power = pow(s / level, -2.0 * b / (m.vol * m.vol));
    if (cp > 0)
        return discount * fmax(s - strike, 0.0) + s * carry * cdf(d1) - level * discount * cdf(d1 - root) +
               s * discount * k * (-power * cdf(d1 - shift) + growth * cdf(d1));
    return discount * fmax(strike - s, 0.0) - s * carry * cdf(-d1) + level * discount * cdf(-d1 + root) +
           s * discount * k * (power * cdf(-d1 + shift) - growth * cdf(-d1));
}

// Cox-Ross-Rubinstein tree with exercise allowed every `every` steps.
static double binomial(const Flat& m, double strike, double t, double cp, int steps, int every) {
    double dt = t / steps;
    double up = exp(m.vol * sqrt(dt));
    double p = (exp((m.rate - m.dividend) * dt) - 1.0 / up) / (up - 1.0 / up);
    if (!(p > 0.0 && p < 1.0)) return NAN;
    double discount = exp(-m.rate * dt);
    std::vector<double> value(steps + 1);
    for (int j = 0; j <= steps; ++j) value[j] = fmax(cp * (m.spot * pow(up, 2 * j - steps) - strike), 0.0);
    for (int n = steps - 1; n >= 0; --n) {
        for (int j = 0; j <= n; ++j) value[j] = discount * (p * value[j + 1] + (1.0 - p) * value[j]);
        if (n % every == 0 && n > 0)
            for (int j = 0; j <= n; ++j) value[j] = fmax(value[j], cp * (m.spot * pow(up, 2 * j - n) - strike));
    }
    return value[0];
}

// European option under Heston: Lewis's (2001) integral on [0, 400], 200 panels of 16 Gauss-Legendre nodes.
static double heston(double spot, double strike, double t, double cp, double rate, double dividend, double v0,
                     double kappa, double theta, double xi, double rho) {
    typedef std::complex<double> cd;
    const int nodes = 16, panels = 200;
    const double u_max = 400.0;
    double x[nodes], w[nodes];
    for (int i = 0; i < nodes; ++i) {  // roots of the Legendre polynomial by Newton's method
        double z = cos(PI * (i + 0.75) / (nodes + 0.5)), slope = 1.0;
        for (int round = 0; round < 50; ++round) {
            double p0 = 1.0, p1 = z;
            for (int k = 2; k <= nodes; ++k) {
                double p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            slope = nodes * (z * p1 - p0) / (z * z - 1.0);
            double move = p1 / slope;
            z -= move;
            if (fabs(move) < 1e-15) break;
        }
        x[i] = z;
        w[i] = 2.0 / ((1.0 - z * z) * slope * slope);
    }
    auto characteristic = [&](cd u) {
        cd iu = cd(0.0, 1.0) * u;
        cd b = kappa - rho * xi * iu;
        cd d = std::sqrt(b * b + xi * xi * (iu + u * u));
        cd g = (b - d) / (b + d);
        cd decay = std::exp(-d * t);
        cd c = kappa * theta / (xi * xi) * ((b - d) * t - 2.0 * std::log((1.0 - g * decay) / (1.0 - g)));
        cd dd = (b - d) / (xi * xi) * (1.0 - decay) / (1.0 - g * decay);
        return std::exp(c + dd * v0);
    };
    double discount = exp(-rate * t);
    double forward = spot * exp(-dividend * t) / discount;
    double k = log(forward / strike);
    double half = 0.5 * u_max / panels, sum = 0.0;
    for (int panel = 0; panel < panels; ++panel) {
        double mid = (2 * panel + 1) * half;
        for (int i = 0; i < nodes; ++i) {
            double u = mid + half * x[i];
            cd phi = characteristic(cd(u, -0.5));
            sum += half * w[i] * (std::exp(cd(0.0, u * k)) * phi).real() / (u * u + 0.25);
        }
    }
    // A very short maturity or a tiny variance pushes the integrand past 400: the cut integral is then no reference.
    if (!(std::abs(characteristic(cd(u_max, -0.5))) / u_max < 1e-9)) return NAN;
    double call = discount * (forward - sqrt(forward * strike) / PI * sum);
    return cp > 0 ? call : call - discount * (forward - strike);
}

}  // namespace reference
