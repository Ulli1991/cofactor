// Ordinary numerical code as it occurs in the codes under test: a table lookup with an integer cast, integer helpers
// from <cmath>/<algorithm>, literals, mixed int/double arithmetic. tests/test_dual.cc includes this file twice, once as
// it is and once re-typed (#define double cofactor::Dual, #define std cofactor_dual_std), exactly as a harness does,
// and compares value (bitwise) and derivative. No include guard on purpose.
static const double tk_table[5] = {1.0, 1.5, 0.25, 3.0, 2.0};

static int int_helpers(int i, int j)
{
    int d = std::abs(i - j);                 /* must stay the integer abs */
    int lo = std::min(i, j), hi = std::max(i, j);
    long n = std::lround(2.6);               /* a literal stays a plain double */
    return d + lo + hi + (int)n;
}

static double table_kernel(double x, int i, int j)
{
    int k = (int)(x * 1.0);                  /* table cell: integer cast of a floating-point expression */
    if(k > 3) {k = 3;}
    int k2 = (int)std::floor(x);             /* same cell through floor */
    std::size_t cells = 4;
    double w = cells;                        /* size_t -> double */
    double f = x - k2;                       /* position in the cell */
    double y = tk_table[k] + (tk_table[k + 1] - tk_table[k]) * f;   /* linear interpolation */
    double ip = 0;
    double frac = std::modf(x, &ip);         /* frac == f */
    y += 0.125 * frac * frac + std::pow(x, 2) / w + std::pow(x, 3L) * 1e-2;
    y += std::fmax(x, 0.5) * std::sqrt(2.0) + std::fabs(x - 1.0) + std::asinh(x) + std::ldexp(x, 1);
    y += std::abs(i - j) * x + (std::signbit(x) ? 1.0 : 0.0) + (std::isnan(x) ? 1.0 : 0.0);
    y += (x > 1 ? x : 1) + std::rint(x) + std::hypot(x, 2.0) + std::exp(-x) * (unsigned)3;
    return y;
}
