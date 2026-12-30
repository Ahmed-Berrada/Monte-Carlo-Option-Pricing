// Browser entry points: the same core, compiled to WebAssembly by tools/build_web.py. layout.h, core.h and
// reference.h are prepended by compile.py.
//
// The page has no Python, so this file does what engine/build.py, engine/stats.py and american.py do there: lay out
// the parameters the core reads, sum its output in batches, and turn the sums into estimates. It simulates nothing
// itself. tests/test_web.py compiles it natively and holds it to the Python engine on the same seeds.
//
// Protocol: a ticket is text, one "group.key=value" per line, with the names of the HTTP API. web_start() checks it
// and returns "" or a sentence for the visitor; web_advance() runs one batch and returns the fraction done;
// web_result() returns the JSON the HTTP API would, for the paths simulated so far.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <map>
#include <string>

#define WEB_EXPORT extern "C" __attribute__((visibility("default"), used))

namespace web {

typedef std::vector<double> Doubles;

const double Z95 = 1.959963984540054;
const double SPOT_BUMP = 0.01, VOL_BUMP = 0.01, RATE_BUMP = 0.001;  // as in engine/run.py
const int BATCHES = 40;
const double STORE_LIMIT = 256e6;  // bytes of stored levels an American option may use

std::string format(const char* pattern, double a, double b = 0.0, double c = 0.0) {
    char buffer[400];
    snprintf(buffer, sizeof buffer, pattern, a, b, c);
    return buffer;
}

// ---------------------------------------------------------------------------------------------------------------
// The ticket
// ---------------------------------------------------------------------------------------------------------------

struct Ticket {
    std::map<std::string, std::string> fields;
    std::string error;  // the first problem found

    explicit Ticket(const char* text) {
        for (const char* line = text; *line;) {
            const char* end = strchr(line, '\n');
            if (!end) end = line + strlen(line);
            const char* equal = (const char*)memchr(line, '=', end - line);
            if (equal) fields[std::string(line, equal)] = std::string(equal + 1, end);
            line = *end ? end + 1 : end;
        }
    }
    void fail(const std::string& message) {
        if (error.empty()) error = message;
    }
    std::string text(const char* key) {
        auto found = fields.find(key);
        if (found == fields.end()) {
            fail(std::string("The ticket has no field ") + key + ".");
            return "";
        }
        return found->second;
    }
    bool is(const char* key, const char* value) { return text(key) == value; }
    bool flag(const char* key) { return is(key, "true"); }
    // The position of the field's value among `names`, separated by spaces.
    int choice(const char* key, const char* names) {
        std::string wanted = text(key), all = names;
        int index = 0;
        for (size_t from = 0; from <= all.size(); ++index) {
            size_t to = std::min(all.find(' ', from), all.size());
            if (all.compare(from, to - from, wanted) == 0) return index;
            from = to + 1;
        }
        fail("\"" + wanted + "\" is not available in the browser.");
        return 0;
    }
    double number(const std::string& raw, const std::string& label, double lo, double hi, bool open) {
        std::string s = raw;
        while (!s.empty() && s.front() == ' ') s.erase(0, 1);
        while (!s.empty() && s.back() == ' ') s.pop_back();
        char* end = nullptr;
        double value = strtod(s.c_str(), &end);
        if (s.empty()) {
            fail(label + " is empty: enter a number.");
        } else if (*end || s.find_first_not_of("0123456789+-.eE") != std::string::npos) {
            fail(label + ": \"" + s.substr(0, 40) + "\" is not a number.");
        } else if (!(open ? value > lo : value >= lo) || !(value <= hi)) {
            fail(label + (open ? format(" must be above %.10g and at most %.10g; it is %.10g.", lo, hi, value)
                               : format(" must be between %.10g and %.10g; it is %.10g.", lo, hi, value)));
        } else {
            return value;
        }
        return hi;
    }
    double number(const char* key, const char* label, double lo, double hi, bool open = false) {
        return number(text(key), label, lo, hi, open);
    }
    int whole(const char* key, const char* label, double lo, double hi) {
        double value = number(key, label, lo, hi);
        if (value != floor(value)) fail(std::string(label) + " must be a whole number.");
        return (int)value;
    }
    Doubles numbers(const char* key, const char* label, double lo, double hi, bool open) {
        Doubles out;
        std::string all = text(key);
        for (size_t from = 0; from <= all.size();) {
            size_t to = std::min(all.find(',', from), all.size());
            out.push_back(number(all.substr(from, to - from), label, lo, hi, open));
            from = to + 1;
        }
        return out;
    }
};

struct Market {
    int n = 1;
    bool heston = false;
    Doubles spot, vol;
    double rate = 0, dividend = 0;
    double v0 = 0, kappa = 0, theta = 0, xi = 0, rho = 0;
    Doubles chol;

    // Spots multiplied (all of them, or one asset), volatilities and rate shifted.
    Market moved(double factor, int asset, double vol_shift, double rate_shift) const {
        Market m = *this;
        for (int i = 0; i < n; ++i)
            if (asset < 0 || asset == i) m.spot[i] *= factor;
        for (double& v : m.vol) v += vol_shift;
        m.v0 = pow(sqrt(v0) + vol_shift, 2);
        m.theta = pow(sqrt(theta) + vol_shift, 2);
        m.rate += rate_shift;
        return m;
    }
    reference::Flat flat() const { return {spot[0], rate, dividend, vol[0]}; }
};

struct Product {
    enum Type { EUROPEAN, DIGITAL, BARRIER, ASIAN, LOOKBACK, AUTOCALL, AMERICAN } type = EUROPEAN;
    int agg = AGG_SINGLE, payoff = PAY_VANILLA, bar = BAR_NONE;
    double cp = 1, strike = 0, maturity = 1, cash = 1, barrier = 0, rebate = 0, ki_barrier = -1;
    double autocall_barrier = 0, coupon_barrier = 0, coupon = 0;
    int first_call = 1;
    bool relative = false, continuous = false, include_start = false, geometric = false, floating = false;
    bool memory = false, ki_monitored = false;
    Doubles fixing, weights, monitor, average, observations;
};

Doubles schedule(int count, double maturity) {
    Doubles times;
    for (int k = 0; k < count; ++k) times.push_back(maturity * (k + 1) / count);
    return times;
}

Market read_market(Ticket& t, bool several) {
    Market m;
    m.heston = t.choice("model.type", "black_scholes heston") == 1;
    m.spot = t.numbers("model.spot", "Spot", 0, 1e7, true);
    m.n = (int)m.spot.size();
    if (!several && m.n > 1) t.fail("This product pays on one asset: give one spot.");
    if (m.n > MC_MAX_ASSETS) {
        t.fail(format("At most %g assets; there are %g.", MC_MAX_ASSETS, m.n));
        m.n = 1;
    }
    m.rate = t.number("model.rate", "Rate (0.03 is 3 %)", -0.2, 0.5);
    m.dividend = t.number("model.dividend", "Dividend yield (0.01 is 1 %)", -0.2, 0.5);
    if (m.heston) {
        m.v0 = t.number("model.v0", "Initial variance", 0, 4);
        m.kappa = t.number("model.kappa", "Mean reversion", 0, 50, true);
        m.theta = t.number("model.theta", "Long-run variance", 0, 4, true);
        m.xi = t.number("model.xi", "Vol of vol", 0, 5, true);
        m.rho = t.number("model.rho", "Spot-vol correlation", -0.999, 0.999);
    } else {
        m.vol = t.numbers("model.vol", "Volatility (0.2 is 20 %)", 0.001, 3, true);
        if (m.vol.size() == 1) m.vol.assign(m.n, m.vol[0]);
        if ((int)m.vol.size() != m.n) {
            t.fail(format("There are %g spots and %g volatilities: give one volatility per asset.", m.n,
                          (double)m.vol.size()));
            m.vol.assign(m.n, 0.2);
        }
    }
    double corr = m.n > 1 ? t.number("model.correlation", "Correlation between assets", -0.989, 0.989) : 0.0;
    if (m.n > 1 && corr <= -1.0 / (m.n - 1))
        t.fail(format("A common correlation of %g is not possible between %g assets.", corr, m.n));
    m.chol.assign(m.n * m.n, 0.0);
    for (int i = 0; i < m.n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = i == j ? 1.0 : corr;
            for (int k = 0; k < j; ++k) sum -= m.chol[i * m.n + k] * m.chol[j * m.n + k];
            m.chol[i * m.n + j] = i == j ? sqrt(sum) : sum / m.chol[j * m.n + j];
        }
    }
    return m;
}

Product read_product(Ticket& t, const Doubles& spot) {
    Product p;
    const int n = (int)spot.size();
    p.type = (Product::Type)t.choice("product.type", "european digital barrier asian lookback autocall american");
    p.agg = t.choice("product.underlying", "single basket worst best");
    p.maturity = t.number("product.maturity", "Maturity, in years,", 0, 30, true);
    p.relative = p.type == Product::AUTOCALL || p.agg != AGG_SINGLE;
    p.weights.assign(n, 1.0 / n);
    if (p.relative) p.fixing = spot;
    else p.fixing.assign(n, 1.0);

    if (p.type == Product::AUTOCALL) {
        p.payoff = PAY_AUTOCALL;
        p.strike = 1.0;
        p.observations = schedule(t.whole("product.observations", "The number of observation dates", 1, 400), p.maturity);
        p.first_call = t.whole("product.first_call", "The first callable date", 1, 400);
        if (p.first_call > (int)p.observations.size())
            t.fail("The first callable date cannot come after the last observation date.");
        p.autocall_barrier = t.number("product.autocall_barrier", "Autocall barrier (1 is the initial level)", 0, 100, true);
        p.coupon_barrier = t.number("product.coupon_barrier", "Coupon barrier (1 is the initial level)", 0, 100, true);
        p.coupon = t.number("product.coupon", "Coupon per period (0.02 is 2 %)", 0, 1);
        p.ki_barrier = t.number("product.ki_barrier", "Knock-in barrier (1 is the initial level)", 0, 100);
        p.memory = t.flag("product.memory");
        p.ki_monitored = p.continuous = t.choice("product.ki_monitoring", "maturity continuous") == 1;
        return p;
    }
    p.cp = t.choice("product.kind", "call put") == 0 ? 1.0 : -1.0;
    p.floating = p.type == Product::LOOKBACK && t.flag("product.floating");
    if (!p.floating) p.strike = t.number("product.strike", "Strike", 0, 1e7, true);
    if (p.relative && p.strike > 10)
        t.fail("On several assets, levels are performances: a strike of 1 is at the money.");
    if (p.type == Product::DIGITAL) {
        p.payoff = PAY_DIGITAL;
        p.cash = t.number("product.cash", "Cash paid", 0, 1e7, true);
    } else if (p.type == Product::BARRIER || p.type == Product::LOOKBACK) {
        p.continuous = t.is("product.monitoring", "continuous");
        if (!p.continuous)
            p.monitor = schedule(t.whole("product.monitoring", "The number of dates the level is watched on", 1, 400), p.maturity);
        if (p.type == Product::LOOKBACK) {
            p.payoff = PAY_LOOKBACK;
            p.include_start = true;
        } else {
            const int types[] = {BAR_UP_OUT, BAR_DOWN_OUT, BAR_UP_IN, BAR_DOWN_IN};
            p.bar = types[t.choice("product.direction", "up-and-out down-and-out up-and-in down-and-in")];
            p.barrier = t.number("product.barrier", "Barrier", 0, 1e7, true);
            p.rebate = t.number("product.rebate", "Rebate", 0, 1e7);
            p.include_start = p.continuous;
        }
    } else if (p.type == Product::ASIAN) {
        p.payoff = PAY_ASIAN;
        p.average = schedule(t.whole("product.observations", "The number of averaging dates", 1, 400), p.maturity);
        p.geometric = t.choice("product.average", "arithmetic geometric") == 1;
    } else if (p.type == Product::AMERICAN) {
        p.observations = schedule(t.whole("product.exercise", "The number of exercise dates", 1, 400), p.maturity);
    }
    return p;
}

// ---------------------------------------------------------------------------------------------------------------
// The flat arrays of the core (engine/build.py)
// ---------------------------------------------------------------------------------------------------------------

struct Plan {
    std::vector<int> ip, sflag, sobs;
    Doubles gp, sp, times;
    int scenarios = 0, n_aux = 2, draws = 1;
    bool bridge = false;
    double control_expectation = 0;
    unsigned dirs[32] = {0};

    void run(long long samples, long long offset, u64 seed, double* sums, double* aux) const {
        run_thread(ip.data(), gp.data(), sflag.data(), sobs.data(), sp.data(), dirs, samples, 0, 1, offset, (u32)seed,
                   (u32)(seed >> 32), sums, aux);
    }
    void store(long long paths, long long offset, u64 seed, double* levels, double* payoff) const {
        for (long long k = 0; k < paths; ++k)
            store_path(ip.data(), gp.data(), sflag.data(), sobs.data(), sp.data(), dirs, k, offset, (u32)seed,
                       (u32)(seed >> 32), levels, payoff);
    }
};

int nearest(const Doubles& times, double t) {
    int best = 0;
    for (int j = 1; j < (int)times.size(); ++j)
        if (fabs(times[j] - t) < fabs(times[best] - t)) best = j;
    return best;
}

Doubles merged(Doubles points, double tolerance) {
    std::sort(points.begin(), points.end());
    Doubles times;
    for (double t : points)
        if (times.empty() || t - times.back() > tolerance) times.push_back(t);
    return times;
}

Plan make_plan(const Product& p, const std::vector<Market>& markets, bool antithetic) {
    Plan plan;
    const Market& base = markets[0];
    const int n = base.n, n_obs = (int)p.observations.size();
    const bool watched = p.bar != BAR_NONE || p.payoff == PAY_LOOKBACK;
    plan.bridge = watched && p.continuous && !base.heston && n == 1;
    Doubles points = {p.maturity};
    for (const Doubles* dates : {&p.monitor, &p.average, &p.observations})
        points.insert(points.end(), dates->begin(), dates->end());
    if (base.heston || (p.continuous && !plan.bridge)) {
        int count = std::max(1, (int)ceil(p.maturity * (p.continuous ? 252 : 52) - 1e-9));
        for (int k = 1; k <= count; ++k) points.push_back(p.maturity * k / count);
    }
    plan.times = merged(points, 1e-10);
    const Doubles& times = plan.times;
    const int steps = (int)times.size();
    auto from = [&](int j) { return j ? times[j - 1] : 0.0; };

    plan.gp.assign(GP_HEADER + steps, 0.0);
    for (int j = 0; j < steps; ++j) plan.gp[GP_HEADER + j] = times[j] - from(j);
    plan.sflag.assign(steps, p.continuous ? SF_MONITOR : 0);
    plan.sobs.assign(steps, -1);
    for (double t : p.monitor) plan.sflag[nearest(times, t)] |= SF_MONITOR;
    for (double t : p.average) plan.sflag[nearest(times, t)] |= SF_AVERAGE;
    for (int k = 0; k < n_obs; ++k) plan.sobs[nearest(times, p.observations[k])] = k;

    const bool control = p.payoff == PAY_ASIAN && !p.geometric && !base.heston && n == 1;
    if (control) {
        reference::Flat scaled = base.flat();
        scaled.spot /= p.fixing[0];
        plan.control_expectation = reference::geometric_asian(scaled, p.strike, p.average, p.maturity, p.cp);
    }
    plan.scenarios = (int)markets.size();
    plan.n_aux = p.payoff == PAY_AUTOCALL ? n_obs + 1 : 2;
    plan.draws = base.heston ? 2 * n : n + (p.payoff == PAY_LOOKBACK && plan.bridge ? 1 : 0);

    std::vector<int>& ip = plan.ip;
    ip.assign(IP_SIZE, 0);
    int offset = 0;
    auto reserve = [&](int slot, int size) { ip[slot] = offset; offset += size; };
    reserve(IP_OFF_SPOT, n);
    reserve(IP_OFF_REF, n);
    reserve(IP_OFF_WEIGHT, n);
    reserve(IP_OFF_CHOL, n * n);
    reserve(IP_OFF_MU, n * steps);
    reserve(IP_OFF_SV, n * steps);
    reserve(IP_OFF_HESTON, n * HS_SIZE);
    reserve(IP_OFF_PP, PP_SIZE);
    for (int slot : {IP_OFF_OBS_DF, IP_OFF_AC_BAR, IP_OFF_CPN_BAR, IP_OFF_CPN}) reserve(slot, n_obs);
    ip[IP_SP_STRIDE] = offset;
    ip[IP_OFF_DT] = GP_HEADER;
    ip[IP_N_ASSETS] = n;
    ip[IP_N_STEPS] = steps;
    ip[IP_MODEL] = base.heston ? MODEL_HESTON : MODEL_BS;
    ip[IP_AGG] = p.agg;
    ip[IP_PAYOFF] = p.payoff;
    ip[IP_BAR_TYPE] = p.bar;
    ip[IP_BAR_BRIDGE] = plan.bridge;
    ip[IP_INCLUDE_START] = p.include_start;
    ip[IP_ASIAN_GEO] = p.geometric;
    ip[IP_LOOKBACK_FLOATING] = p.floating;
    ip[IP_AC_MEMORY] = p.memory;
    ip[IP_AC_KI_MONITORED] = p.ki_monitored;
    ip[IP_CONTROL] = control ? CTRL_GEO_ASIAN : CTRL_NONE;
    ip[IP_ANTITHETIC] = antithetic;
    ip[IP_RNG] = RNG_PHILOX;
    ip[IP_N_OBS] = n_obs;
    ip[IP_N_SCEN] = plan.scenarios;
    ip[IP_N_AUX] = plan.n_aux;

    plan.sp.assign((size_t)offset * markets.size(), 0.0);
    for (size_t s = 0; s < markets.size(); ++s) {
        const Market& m = markets[s];
        double* block = plan.sp.data() + s * offset;
        std::copy(m.spot.begin(), m.spot.end(), block + ip[IP_OFF_SPOT]);
        std::copy(p.fixing.begin(), p.fixing.end(), block + ip[IP_OFF_REF]);
        std::copy(p.weights.begin(), p.weights.end(), block + ip[IP_OFF_WEIGHT]);
        std::copy(m.chol.begin(), m.chol.end(), block + ip[IP_OFF_CHOL]);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < steps; ++j) {
                double dt = times[j] - from(j);
                double carry = m.rate * dt - m.dividend * dt;
                double variance = m.heston ? 0.0 : m.vol[i] * m.vol[i] * dt;
                block[ip[IP_OFF_MU] + i * steps + j] = carry - 0.5 * variance;
                block[ip[IP_OFF_SV] + i * steps + j] = sqrt(variance);
            }
            double* h = block + ip[IP_OFF_HESTON] + i * HS_SIZE;
            h[HS_V0] = m.v0;
            h[HS_KAPPA] = m.kappa;
            h[HS_THETA] = m.theta;
            h[HS_XI] = m.xi;
            h[HS_RHO] = m.rho;
        }
        double* pp = block + ip[IP_OFF_PP];
        pp[PP_STRIKE] = p.strike;
        pp[PP_CP] = p.cp;
        pp[PP_NOTIONAL] = 1.0;
        pp[PP_BARRIER] = p.barrier;
        pp[PP_REBATE] = p.rebate;
        pp[PP_KI_BARRIER] = p.ki_barrier;
        pp[PP_DF_FINAL] = exp(-m.rate * p.maturity);
        pp[PP_CASH] = p.cash;
        for (int k = 0; k < n_obs; ++k) {
            bool callable = k + 1 >= p.first_call && k + 1 < n_obs;
            block[ip[IP_OFF_OBS_DF] + k] = exp(-m.rate * p.observations[k]);
            block[ip[IP_OFF_AC_BAR] + k] = callable ? p.autocall_barrier : 1e30;
            block[ip[IP_OFF_CPN_BAR] + k] = p.coupon_barrier;
            block[ip[IP_OFF_CPN] + k] = p.coupon;
        }
    }
    return plan;
}

// ---------------------------------------------------------------------------------------------------------------
// From sums to estimates (engine/stats.py)
// ---------------------------------------------------------------------------------------------------------------

struct Estimate {
    double value = 0, error = 0;
};

struct Sums {
    Doubles sums, aux;
    long long samples = 0;

    const double* row(int s) const { return sums.data() + s * OUT_SIZE; }
    double covariance(int s, int t) const {
        if (s < t) std::swap(s, t);
        double cross = s == t ? row(s)[1] : t == 0 ? row(s)[2] : row(s)[6];  // else t == s - 1
        return (cross - row(s)[0] * row(t)[0] / samples) / (samples - 1);
    }
    // sum(weight x price of the scenario), with the standard error of the combination.
    Estimate combination(std::initializer_list<std::pair<int, double>> weights) const {
        Estimate e;
        double variance = 0;
        for (auto& a : weights) {
            e.value += a.second * row(a.first)[0] / samples;
            for (auto& b : weights) variance += a.second * b.second * covariance(a.first, b.first);
        }
        e.error = sqrt(fmax(variance, 0.0) / samples);
        return e;
    }
};

// ---------------------------------------------------------------------------------------------------------------
// The run in progress
// ---------------------------------------------------------------------------------------------------------------

struct Point {
    long long paths;
    Estimate e;
};

struct Reference {
    double value = NAN;
    std::string method;
    bool exact = true;
};

struct Run {
    Reference reference;
    Market market;
    Product product;
    Plan plan;
    long long paths = 0, samples = 0;
    int batches = 1, done = 0;
    u64 seed = 0;
    bool antithetic = false, greeks = false;
    Doubles spot_moves, vol_moves;
    Sums totals;
    std::vector<Point> convergence;

    // American option (Longstaff-Schwartz): stored paths, cash flows and the fitted rule, a cubic per date.
    Doubles levels, value;
    std::vector<Doubles> rule;
    double sum = 0, sum_sq = 0, european = 0;
    long long early = 0;

    bool american() const { return product.type == Product::AMERICAN; }
    long long edge(int batch, long long total) const { return total * batch / batches; }

    double advance();
    void simulate();
    void fit_store();
    void fit_rule();
    void apply_rule();
    double intrinsic(double level) const { return fmax(product.cp * (level - product.strike), 0.0); }
};

static Run run;
static std::string answer;

double Run::advance() {
    if (!american()) {
        if (done < batches) simulate();
        return (double)done / batches;
    }
    // Simulate the paths the rule is fitted on, fit it, then value it on fresh paths.
    const int total = 2 * batches + 1;
    if (done < batches) fit_store();
    else if (done == batches) fit_rule();
    else if (done < total) apply_rule();
    return (double)done / total;
}

void Run::simulate() {
    long long start = edge(done, samples), stop = edge(done + 1, samples);
    Doubles sums(plan.scenarios * OUT_SIZE, 0.0), aux(plan.n_aux, 0.0);
    plan.run(stop - start, start, seed, sums.data(), aux.data());
    for (size_t k = 0; k < sums.size(); ++k) totals.sums[k] += sums[k];
    for (size_t k = 0; k < aux.size(); ++k) totals.aux[k] += aux[k];
    totals.samples += stop - start;
    ++done;
    convergence.push_back({totals.samples * (antithetic ? 2 : 1), totals.combination({{0, 1.0}})});
}

void Run::fit_store() {
    const int m = (int)product.observations.size();
    long long start = edge(done, paths), stop = edge(done + 1, paths);
    Doubles payoff(stop - start);
    plan.store(stop - start, start, seed, levels.data() + start * m, payoff.data());
    ++done;
}

// The continuation value at each exercise date, last to first: a cubic in level / strike fitted by least squares on
// the paths that are in the money, from the normal equations.
void Run::fit_rule() {
    const int m = (int)product.observations.size(), size = 4;
    rule.assign(m, Doubles());
    value.resize(paths);
    for (long long p = 0; p < paths; ++p) value[p] = intrinsic(levels[p * m + m - 1]);
    for (int k = m - 2; k >= 0; --k) {
        double df = exp(-market.rate * product.observations[k + 1]) / exp(-market.rate * product.observations[k]);
        double a[size][size + 1] = {{0}};
        long long in_the_money = 0;
        for (long long p = 0; p < paths; ++p) {
            value[p] *= df;
            double level = levels[p * m + k];
            if (!(intrinsic(level) > 0)) continue;
            ++in_the_money;
            double x = level / product.strike, basis[size] = {1, x, x * x, x * x * x};
            for (int i = 0; i < size; ++i) {
                for (int j = 0; j < size; ++j) a[i][j] += basis[i] * basis[j];
                a[i][size] += basis[i] * value[p];
            }
        }
        if (in_the_money <= 4 * size) continue;
        bool singular = false;
        for (int i = 0; i < size && !singular; ++i) {  // Gaussian elimination with partial pivoting
            int pivot = i;
            for (int r = i + 1; r < size; ++r)
                if (fabs(a[r][i]) > fabs(a[pivot][i])) pivot = r;
            singular = !(fabs(a[pivot][i]) > 0);
            for (int c = 0; c <= size; ++c) std::swap(a[i][c], a[pivot][c]);
            for (int r = i + 1; r < size && !singular; ++r) {
                double factor = a[r][i] / a[i][i];
                for (int c = i; c <= size; ++c) a[r][c] -= factor * a[i][c];
            }
        }
        if (singular) continue;
        Doubles beta(size);
        for (int i = size - 1; i >= 0; --i) {
            beta[i] = a[i][size];
            for (int c = i + 1; c < size; ++c) beta[i] -= a[i][c] * beta[c];
            beta[i] /= a[i][i];
        }
        rule[k] = beta;
        for (long long p = 0; p < paths; ++p) {
            double level = levels[p * m + k], exercise = intrinsic(level), x = level / product.strike;
            if (exercise > 0 && exercise > beta[0] + x * (beta[1] + x * (beta[2] + x * beta[3]))) value[p] = exercise;
        }
    }
    ++done;
}

void Run::apply_rule() {
    const int m = (int)product.observations.size(), batch = done - batches - 1;
    long long start = edge(batch, paths), stop = edge(batch + 1, paths), count = stop - start;
    Doubles payoff(count);
    plan.store(count, paths + start, seed, levels.data(), payoff.data());
    for (long long p = 0; p < count; ++p) {
        const double* path = levels.data() + p * m;
        int k = 0;
        for (; k < m - 1; ++k) {
            if (rule[k].empty()) continue;
            const Doubles& b = rule[k];
            double exercise = intrinsic(path[k]), x = path[k] / product.strike;
            if (exercise > 0 && exercise > b[0] + x * (b[1] + x * (b[2] + x * b[3]))) break;
        }
        double y = intrinsic(path[k]) * exp(-market.rate * product.observations[k]);
        sum += y;
        sum_sq += y * y;
        early += k < m - 1;
        european += intrinsic(path[m - 1]) * exp(-market.rate * product.observations[m - 1]);
    }
    totals.samples = stop;
    double mean = sum / stop;
    ++done;
    convergence.push_back({stop, {mean, sqrt(fmax(sum_sq - stop * mean * mean, 0.0) / (stop - 1) / stop)}});
}

// ---------------------------------------------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------------------------------------------

std::string js(double x) { return x - x == 0 ? format("%.17g", x) : "null"; }  // NaN and infinity have no JSON
std::string js(bool x) { return x ? "true" : "false"; }
std::string js(long long x) { return std::to_string(x); }

template <class T, class F>
std::string js_list(const T& items, F each) {
    std::string out = "[";
    for (const auto& item : items) out += (out.size() > 1 ? "," : "") + each(item);
    return out + "]";
}
std::string js_list(const Doubles& items) {
    return js_list(items, [](double x) { return js(x); });
}
std::string js(const Estimate& e) {
    return "{\"value\":" + js(e.value) + ",\"std_error\":" + js(e.error) + ",\"half_width\":" + js(Z95 * e.error) + "}";
}

Reference reference_of(const Product& p, const Market& m) {
    if (p.agg != AGG_SINGLE || p.relative) return {};
    if (m.heston) {
        if (p.type != Product::EUROPEAN) return {};
        return {reference::heston(m.spot[0], p.strike, p.maturity, p.cp, m.rate, m.dividend, m.v0, m.kappa, m.theta,
                                  m.xi, m.rho), "Fourier inversion (Lewis)"};
    }
    const reference::Flat flat = m.flat();
    switch (p.type) {
        case Product::EUROPEAN: return {reference::european(flat, p.strike, p.maturity, p.cp), "Black-Scholes"};
        case Product::DIGITAL:
            return {reference::digital(flat, p.strike, p.maturity, p.cp, p.cash), "Black-Scholes digital"};
        case Product::ASIAN:
            if (!p.geometric) return {};
            return {reference::geometric_asian(flat, p.strike, p.average, p.maturity, p.cp), "geometric average (lognormal)"};
        case Product::BARRIER:
            if (!p.continuous) return {};
            return {reference::barrier(flat, p.strike, p.maturity, p.barrier, p.bar == BAR_UP_OUT || p.bar == BAR_UP_IN,
                                       p.bar == BAR_UP_IN || p.bar == BAR_DOWN_IN, p.cp, p.rebate), "Reiner-Rubinstein"};
        case Product::LOOKBACK:
            if (!p.continuous) return {};
            return {reference::lookback(flat, p.maturity, p.cp, p.floating, p.strike),
                    p.floating ? "Goldman-Sosin-Gatto" : "Conze-Viswanathan"};
        case Product::AMERICAN: {
            int dates = (int)p.observations.size(), every = std::max(1, 2000 / dates), steps = dates * every;
            return {reference::binomial(flat, p.strike, p.maturity, p.cp, steps, every),
                    "binomial tree, " + std::to_string(steps) + " steps", false};
        }
        default: return {};
    }
}

// The answer so far: it can be read after any batch, which is how the page shows the price settling.
std::string result() {
    if (run.convergence.empty()) return "null";  // an American option whose rule is still being fitted
    const Product& p = run.product;
    const Sums& totals = run.totals;
    Estimate price;
    std::string control, greeks = "null", diagnostics;
    const double evaluations = (double)totals.samples * (run.antithetic ? 2 : 1);

    if (run.american()) {
        price = run.convergence.back().e;
        diagnostics = "\"early_exercise_probability\":" + js((double)run.early / totals.samples) +
                      ",\"european_value_same_paths\":" + js(run.european / totals.samples);
    } else {
        price = totals.combination({{0, 1.0}});
        if (run.plan.ip[IP_CONTROL] == CTRL_GEO_ASIAN) {
            const double* row = totals.row(0);
            const double n = (double)totals.samples;
            double var_y = (row[1] - row[0] * row[0] / n) / (n - 1), var_c = (row[4] - row[3] * row[3] / n) / (n - 1);
            double cov = (row[5] - row[0] * row[3] / n) / (n - 1), beta = 0, kept = 1;
            if (var_c > 0 && var_y > 0) {
                beta = cov / var_c;
                kept = fmax(1.0 - cov * cov / (var_y * var_c), 0.0);
                price.value = row[0] / n - beta * (row[3] / n - run.plan.control_expectation);
                price.error = sqrt(var_y * kept / n);
            }
            control = ",\"control\":{\"kind\":\"geo_asian\",\"beta\":" + js(beta) + ",\"variance_kept\":" + js(kept) + "}";
        }
        if (p.payoff == PAY_AUTOCALL) {
            Doubles called(totals.aux.begin(), totals.aux.end() - 1);
            double life = 0, total = 0;
            for (size_t k = 0; k < called.size(); ++k) {
                called[k] /= evaluations;
                life += called[k] * p.observations[k];
                total += called[k];
            }
            diagnostics = "\"autocall_probability\":" + js_list(called) + ",\"knock_in_loss_probability\":" +
                          js(totals.aux.back() / evaluations) + ",\"expected_life\":" + js(life + (1 - total) * p.maturity);
        } else {
            diagnostics = "\"in_the_money_probability\":" + js(totals.aux[0] / evaluations);
            if (p.bar != BAR_NONE) diagnostics += ",\"barrier_touch_probability\":" + js(totals.aux[1] / evaluations);
        }
        if (run.greeks) {
            std::vector<Estimate> delta, gamma;
            int s = 1;
            for (int i = 0; i < run.market.n; ++i, s += 2) {
                double h = SPOT_BUMP * run.market.spot[i];
                delta.push_back(totals.combination({{s, 0.5 / h}, {s + 1, -0.5 / h}}));
                gamma.push_back(totals.combination({{s, 1 / (h * h)}, {0, -2 / (h * h)}, {s + 1, 1 / (h * h)}}));
            }
            auto each = [](const Estimate& e) { return js(e); };
            greeks = "{\"delta\":" + js_list(delta, each) + ",\"gamma\":" + js_list(gamma, each) +
                     ",\"vega\":" + js(totals.combination({{s, 0.5 / VOL_BUMP}, {s + 1, -0.5 / VOL_BUMP}})) +
                     ",\"rho\":" + js(totals.combination({{s + 2, 0.5 / RATE_BUMP}, {s + 3, -0.5 / RATE_BUMP}})) + "}";
        }
    }

    std::string ref = "null";
    const Reference& r = run.reference;
    if (r.value - r.value == 0) {
        double gap = price.value - r.value;
        // With no spread at all between paths there is no distance in standard errors to speak of.
        double z = price.error > 0 ? gap / price.error : NAN;
        bool inside = price.error > 0 ? fabs(z) <= Z95 : fabs(gap) <= 1e-9 * fmax(1.0, fabs(r.value));
        ref = "{\"value\":" + js(r.value) + ",\"method\":\"" + r.method + "\",\"exact\":" + js(r.exact) + ",\"z\":" + js(z) +
              ",\"inside\":" + js(inside) + ",\"bound\":" + (run.american() ? "\"lower\"" : "null") + "}";
    }
    std::string out = "{\"price\":" + js(price.value) + ",\"std_error\":" + js(price.error) + ",\"half_width\":" +
                      js(Z95 * price.error) + ",\"paths\":" + js((long long)evaluations) +
                      ",\"device\":\"browser\",\"gpu\":null,\"reference\":" + ref + ",\"greeks\":" + greeks +
                      ",\"diagnostics\":{" + diagnostics + "},\"meta\":{\"device\":\"browser\",\"precision\":\"double\"," +
                      "\"rng\":\"philox\",\"antithetic\":" + js(run.antithetic) + ",\"seed\":\"" + std::to_string(run.seed) +
                      "\",\"steps\":" + js((long long)run.plan.times.size()) + ",\"scenarios\":" +
                      js((long long)run.plan.scenarios) + ",\"samples\":" + js(totals.samples) + ",\"barrier_bridge\":" +
                      js(run.plan.bridge) + ",\"monitoring_is_discretised\":" + js(p.continuous && !run.plan.bridge) + control +
                      "},\"convergence\":" + js_list(run.convergence, [](const Point& c) {
                          return "{\"paths\":" + js(c.paths) + ",\"price\":" + js(c.e.value) + ",\"half_width\":" +
                                 js(Z95 * c.e.error) + "}";
                      });
    if (!run.spot_moves.empty()) {
        std::string prices, pnl, errors;
        int s = 1;
        for (size_t i = 0; i < run.spot_moves.size(); ++i) {
            Doubles a, b, c;
            for (size_t j = 0; j < run.vol_moves.size(); ++j, ++s) {
                Estimate move = totals.combination({{s, 1.0}, {0, -1.0}});
                a.push_back(totals.combination({{s, 1.0}}).value);
                b.push_back(move.value);
                c.push_back(move.error);
            }
            const char* comma = i ? "," : "";
            prices += comma + js_list(a);
            pnl += comma + js_list(b);
            errors += comma + js_list(c);
        }
        out += ",\"grid\":{\"spot_moves\":" + js_list(run.spot_moves) + ",\"vol_moves\":" + js_list(run.vol_moves) +
               ",\"base\":" + js(totals.combination({{0, 1.0}}).value) + ",\"price\":[" + prices + "],\"pnl\":[" + pnl +
               "],\"pnl_error\":[" + errors + "],\"device\":\"browser\",\"scenarios\":" + js((long long)run.plan.scenarios) +
               ",\"paths\":" + js((long long)evaluations) + "}";
    }
    return out + "}";
}

u64 read_seed(Ticket& t) {
    std::string raw = t.text("settings.seed");
    if (raw.empty() || raw.size() > 18 || raw.find_first_not_of("0123456789") != std::string::npos)
        t.fail("Seed must be a whole number of at most 18 digits, zero or more.");
    return strtoull(raw.c_str(), nullptr, 10);
}

}  // namespace web

// Checks a ticket and prepares its run. Returns "" or what is wrong with it.
WEB_EXPORT const char* web_start(const char* text) {
    using namespace web;
    run = Run();
    Ticket t(text);
    run.market = read_market(t, !t.is("product.underlying", "single"));
    run.product = read_product(t, run.market.spot);
    t.choice("settings.rng", "philox");
    t.choice("settings.precision", "double");
    run.paths = (long long)t.number("settings.paths", "Paths", 1000, 1 << 28);
    run.seed = read_seed(t);
    run.antithetic = t.flag("settings.antithetic");
    run.greeks = t.flag("settings.greeks");
    if (run.american() && (run.greeks || run.antithetic))
        t.fail("Early exercise is priced on plain paths, without Greeks or antithetic pairs.");
    if (run.antithetic && run.paths % 2) t.fail("Antithetic pairs need an even number of paths.");

    std::vector<Market> markets = {run.market};
    double lowest = 1.0;  // the volatility left after the largest downward move
    auto add = [&](double factor, int asset, double vol, double rate) {
        const Market& m = run.market;
        double least = m.heston ? sqrt(fmin(m.v0, m.theta)) : *std::min_element(m.vol.begin(), m.vol.end());
        if (vol < 0) lowest = fmin(lowest, m.heston && m.v0 == 0 ? 1.0 : least + vol);
        markets.push_back(m.moved(factor, asset, vol, rate));
    };
    if (t.fields.count("grid.spot_moves")) {
        run.spot_moves = t.numbers("grid.spot_moves", "Spot move", -0.95, 2, false);
        run.vol_moves = t.numbers("grid.vol_moves", "Volatility move", -0.5, 1, false);
        if (run.american()) t.fail("The risk grid is not available for early exercise.");
        run.greeks = false;
        for (double spot : run.spot_moves)
            for (double vol : run.vol_moves) add(1.0 + spot, -1, vol, 0);
    } else if (run.greeks) {
        for (int i = 0; i < run.market.n; ++i)
            for (double sign : {1.0, -1.0}) add(1.0 + sign * SPOT_BUMP, i, 0, 0);
        for (double sign : {1.0, -1.0}) add(1, -1, sign * VOL_BUMP, 0);
        for (double sign : {1.0, -1.0}) add(1, -1, 0, sign * RATE_BUMP);
    }
    if (!(lowest > 0)) t.fail("The volatility is too low to be moved down: raise it, or turn the Greeks off.");
    if (t.error.empty()) {
        run.plan = make_plan(run.product, markets, run.antithetic);
        const double steps = (double)run.plan.times.size(), scenarios = run.american() ? 2 : run.plan.scenarios;
        const double unit = steps * run.plan.draws * scenarios, limit = t.number("limits.work", "Work limit", 1, 1e15);
        // "fit": the page asks for as many of these paths as the limit allows, instead of a refusal.
        while (t.fields.count("limits.fit") && run.paths * unit > limit && run.paths >= 2 * 4096) run.paths /= 2;
        const double kept = (double)run.paths * run.product.observations.size() * sizeof(double);
        if (run.paths * unit > limit && !t.fields.count("limits.fit"))
            t.fail(format("This run would take too long in a browser: %.0f time steps on %.0f scenarios for every path. "
                          "Use at most %.0f paths, turn the Greeks off, or shorten the maturity.",
                          steps, scenarios, floor(limit / unit)));
        else if (run.american() && kept > STORE_LIMIT)
            t.fail(format("An American option keeps every path in memory. Use at most %.0f paths with %.0f exercise dates.",
                          floor(STORE_LIMIT / 8 / run.product.observations.size()), run.product.observations.size()));
    }
    if (t.error.empty()) {
        run.samples = run.antithetic ? run.paths / 2 : run.paths;
        run.batches = (int)std::min<long long>(BATCHES, run.samples / 2);
        run.totals.sums.assign(run.plan.scenarios * OUT_SIZE, 0.0);
        run.totals.aux.assign(run.plan.n_aux, 0.0);
        run.reference = reference_of(run.product, run.market);
        if (run.american()) run.levels.resize(run.paths * run.product.observations.size());
    }
    answer = t.error;
    return answer.c_str();
}

// Runs one batch; returns the fraction of the run that is done.
WEB_EXPORT double web_advance() { return web::run.advance(); }

WEB_EXPORT const char* web_result() {
    web::answer = web::result();
    return web::answer.c_str();
}

// `count` paths of the level the product pays on, as in mcpricer/paths.py: the product's own dates, refined to at
// least 120 steps. At most about 400 dates are returned: enough for a drawing.
WEB_EXPORT const char* web_paths(const char* text, int count) {
    using namespace web;
    Ticket t(text);
    Market market = read_market(t, !t.is("product.underlying", "single"));
    Product p = read_product(t, market.spot);
    u64 seed = read_seed(t);
    if (!t.error.empty()) {
        answer = "{\"error\":true}";
        return answer.c_str();
    }
    Doubles points = make_plan(p, {market}, false).times, uniform = schedule(120, p.maturity);
    points.insert(points.end(), uniform.begin(), uniform.end());
    Product level = p;
    level.payoff = PAY_FORWARD;
    level.bar = BAR_NONE;
    level.continuous = level.include_start = false;
    level.monitor.clear();
    level.average.clear();
    level.observations = merged(points, 1e-9);
    Plan plan = make_plan(level, {market}, false);
    const int dates = (int)level.observations.size(), stride = (dates + 399) / 400;
    Doubles levels((size_t)count * dates), payoff(count);
    plan.store(count, 0, seed, levels.data(), payoff.data());

    double start = p.agg == AGG_BASKET || p.agg == AGG_SINGLE ? 0.0 : market.spot[0] / p.fixing[0];
    for (int i = 0; i < market.n; ++i) {
        double x = market.spot[i] / p.fixing[i];
        if (p.agg == AGG_WORST) start = fmin(start, x);
        else if (p.agg == AGG_BEST) start = fmax(start, x);
        else start += p.agg == AGG_BASKET ? p.weights[i] * x : x;
    }
    auto thinned = [&](double first, const double* row) {
        std::string out = "[" + format("%.6g", first);
        for (int j = (dates - 1) % stride; j < dates; j += stride) out += "," + format("%.6g", row[j]);
        return out + "]";
    };
    std::string out = "{\"times\":" + thinned(0.0, level.observations.data()) + ",\"levels\":[";
    for (int k = 0; k < count; ++k) out += (k ? "," : "") + thinned(start, levels.data() + (size_t)k * dates);
    const Doubles& shown = !p.observations.empty() ? p.observations : !p.average.empty() ? p.average : p.monitor;
    const bool note = p.payoff == PAY_AUTOCALL;
    out += "],\"marks\":{\"strike\":" + (p.floating ? "null" : js(p.strike)) + ",\"barrier\":" +
           (p.bar == BAR_NONE ? "null" : js(p.barrier)) + ",\"observation_times\":" + js_list(shown) +
           ",\"autocall_barrier\":";
    if (note) {
        Doubles bars;
        for (int k = 1; k <= (int)p.observations.size(); ++k)
            bars.push_back(k >= p.first_call && k < (int)p.observations.size() ? p.autocall_barrier : NAN);
        out += js_list(bars) + ",\"coupon_barrier\":[" + js(p.coupon_barrier) + "],\"ki_barrier\":" + js(p.ki_barrier);
    } else {
        out += "null,\"coupon_barrier\":null,\"ki_barrier\":null";
    }
    answer = out + "}}";
    return answer.c_str();
}
