// Single-header check and report library for cofactor harnesses (C++14, no dependencies).
// Environment: COFACTOR_BARS = path to bars.txt ("<threshold> [@tag] <row-name prefix>" per line).
// Compile with -DFWD_ONLY when reverse mode cannot be built: cofactor_report() notes it and returns 2 (incomplete).
#ifndef COFACTOR_CHECKS_H
#define COFACTOR_CHECKS_H
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

struct Stat { long n = 0; double max = 0; std::string where; };
static std::map<std::string, Stat> g_stat;

static inline void rec(const std::string &q, double err, const std::string &where)
{
    Stat &s = g_stat[q]; s.n++;
    if(std::isnan(s.max)) {return;}                     /* a NaN stays: later finite records never erase it */
    if(!(err <= s.max)) {s.max = err; s.where = where;} /* NaN is always recorded as the worst */
}
/* A row that could not be evaluated in this build (e.g. a reverse-mode row in a forward-only or Dual build). It is
   printed as NOT RUN, satisfies its bar's presence requirement, is never a PASS, and makes the run INCOMPLETE (2). */
static std::map<std::string, std::string> g_notrun;
static inline void not_run(const std::string &q, const std::string &reason) {g_notrun[q] = reason;}
/* Any non-finite input (NaN or +/-Inf) makes the error NaN so +/-Inf never cancels or divides out to 0.0 */
static inline double relerr(const double *a, const double *b, int n) /* max|a-b| / max|b| */
{
    double d = 0, s = 0;
    for(int q = 0; q < n; q++)
    {
        if(!std::isfinite(a[q]) || !std::isfinite(b[q])) {return NAN;}
        d = std::fmax(d, std::fabs(a[q] - b[q]));
        s = std::fmax(s, std::fabs(b[q]));
    }
    return (s > 0) ? d / s : d;
}
static inline double relerr_s(const double *a, const double *b, const double *s, int n) /* max|a-b| / max(|b|, s) */
{
    double d = 0, m = 0;
    for(int q = 0; q < n; q++)
    {
        if(!std::isfinite(a[q]) || !std::isfinite(b[q]) || !std::isfinite(s[q])) {return NAN;}
        d = std::fmax(d, std::fabs(a[q] - b[q]));
        m = std::fmax(m, std::fmax(std::fabs(b[q]), std::fabs(s[q])));
    }
    return (m > 0) ? d / m : d;
}
static inline void exclude(const std::string &reason, const std::string &where) {rec("EXCLUDED: " + reason, 1, where);}

/* bars: threshold per row-name prefix */
static std::vector<std::pair<std::string, double>> g_bars;
static inline bool tag_matches_cfg(const std::string &cfg, const std::string &tag)
{
    if(tag.empty()) {return false;}
    if(cfg == tag) {return true;}
    std::string padded_cfg = "_" + cfg + "_";
    std::string padded_tag = "_" + tag + "_";
    return padded_cfg.find(padded_tag) != std::string::npos;
}
static inline bool load_bars(const char *path, const std::string &cfg)
{
    std::ifstream in(path);
    if(!in.is_open()) {std::printf("cofactor: no bar file %s\n", path); return false;}
    std::string raw;
    while(std::getline(in, raw))
    {
        while(!raw.empty() && (raw.back() == '\r' || raw.back() == '\n')) {raw.pop_back();}
        std::size_t pos = 0;
        while(pos < raw.size() && (raw[pos] == ' ' || raw[pos] == '\t')) {pos++;}
        if(pos >= raw.size() || raw[pos] == '#') {continue;}
        const char *start = raw.c_str() + pos;
        /* Guard against C99 strtod("inf...") / strtod("nan...") matching prose lines such as "info: ..." */
        if(!((*start >= '0' && *start <= '9') || *start == '.' || *start == '+' || *start == '-')) {continue;}
        char *e = nullptr;
        double t = std::strtod(start, &e);
        if(e == start || !std::isfinite(t) || (*e != ' ' && *e != '\t')) {continue;}
        while(*e == ' ' || *e == '\t') {e++;}
        if(*e == '@')
        {
            char *tag_start = e + 1;
            while(*e && *e != ' ' && *e != '\t') {e++;}
            std::string tag(tag_start, e - tag_start);
            while(*e == ' ' || *e == '\t') {e++;}
            if(!tag_matches_cfg(cfg, tag)) {continue;}
        }
        std::string p(e);
        if(!p.empty()) {g_bars.push_back({p, t});}
    }
    return true;
}
static inline const std::pair<std::string, double> *bar_for(const std::string &row)
{
    const std::pair<std::string, double> *best = nullptr;
    for(const auto &b : g_bars)
        if(row.compare(0, b.first.size(), b.first) == 0 && (!best || b.first.size() > best->first.size()))
            best = &b;
    return best;
}

/* Prints every recorded row against its bar (longest matching prefix). Every bar active for this config must match at least
   one row, so a check that did not run cannot pass silently. Exclusions can be bounded in bars.txt via:
     - "<max_count> [@tag] EXCLUDED:" (or "EXCLUDED: <reason prefix>") to bound the excluded record count s.n <= max_count,
     - "<max_frac>  [@tag] EXCLUDED_FRACTION" to bound excluded / (max_evaluated_row_n + excluded) <= max_frac.
   Returns: 0 pass, 1 fail, 2 incomplete (forward-only build or rows declared not_run()). */
static inline int cofactor_report(const std::string &label)
{
#ifdef FWD_ONLY
    rec("REVERSE SKIPPED: forward-only build (reverse-mode rows absent)", 0, "");
#endif
    int pass = 0, fail = 0, unbarred = 0; long excl = 0, max_eval_n = 0;
    for(const auto &kv : g_notrun) {g_stat.erase(kv.first);} /* declared not run wins over any record */
    for(const auto &kv : g_stat)
    {
        if(kv.first.compare(0, 9, "EXCLUDED:") == 0) {excl += kv.second.n;}
        else if(kv.first.compare(0, 16, "REVERSE SKIPPED:") != 0 && kv.first.compare(0, 17, "EXCLUDED_FRACTION") != 0)
        {
            if(kv.second.n > max_eval_n) {max_eval_n = kv.second.n;}
        }
    }
    bool want_excl_frac = false;
    for(const auto &b : g_bars)
        if(std::string("EXCLUDED_FRACTION").compare(0, b.first.size(), b.first) == 0) {want_excl_frac = true; break;}
    if(want_excl_frac)
    {
        double denom = static_cast<double>(max_eval_n + excl);
        double frac = (denom > 0.0) ? (static_cast<double>(excl) / denom) : (excl > 0 ? 1.0 : 0.0);
        char where_buf[64];
        std::snprintf(where_buf, sizeof(where_buf), "%ld/%ld", excl, max_eval_n + excl);
        Stat &sf = g_stat["EXCLUDED_FRACTION"];
        sf.n = excl; sf.max = frac; sf.where = where_buf;
    }
    for(const auto &kv : g_stat)
    {
        const Stat &s = kv.second;
        const auto *b = bar_for(kv.first);
        std::string v = "-";
        if(kv.first.compare(0, 16, "REVERSE SKIPPED:") == 0) {v = "NOT RUN";}
        else if(kv.first.compare(0, 9, "EXCLUDED:") == 0)
        {
            if(b)
            {
                bool ok = (static_cast<double>(s.n) <= b->second);
                char buf[64]; std::snprintf(buf, sizeof(buf), "excluded (%s, max %.0f)", ok ? "PASS" : "FAIL", b->second);
                v = buf; if(ok) {pass++;} else {fail++;}
            }
            else {v = "excluded";}
        }
        else if(b)
        {
            bool ok = (s.max <= b->second); /* false for NaN */
            char buf[64]; std::snprintf(buf, sizeof(buf), "%s (bar %.3g)", ok ? "PASS" : "FAIL", b->second);
            if(kv.first != "EXCLUDED_FRACTION") {std::snprintf(buf, sizeof(buf), "%s (bar %.0e)", ok ? "PASS" : "FAIL", b->second);}
            v = buf; if(ok) {pass++;} else {fail++;}
        }
        else {unbarred++;}
        std::printf("%-92s n=%6ld max_rel=%.3e  at %s | %s\n", kv.first.c_str(), s.n, s.max, s.where.c_str(), v.c_str());
    }
    /* Check any generic "EXCLUDED:" bar against the total excluded count across all exclusion reasons */
    const std::pair<std::string, double> *total_excl_bar = nullptr;
    for(const auto &b : g_bars)
        if(b.first == "EXCLUDED:" && (!total_excl_bar || b.first.size() > total_excl_bar->first.size()))
            total_excl_bar = &b;
    if(total_excl_bar && static_cast<double>(excl) > total_excl_bar->second)
    {
        std::printf("cofactor: EXCLUDED TOTAL %ld exceeds bar %.0f | FAIL\n", excl, total_excl_bar->second);
        fail++;
    }
    for(const auto &kv : g_notrun)
        std::printf("%-92s n=%6d max_rel=%9s  at  | NOT RUN (%s)\n", kv.first.c_str(), 0, "-", kv.second.c_str());
    for(const auto &b : g_bars)
    {
        if(b.first.compare(0, 9, "EXCLUDED:") == 0) {continue;} /* upper bound on exclusions: 0 exclusions satisfies it */
        bool hit = false;
        for(const auto &kv : g_stat)
            if(kv.first.compare(0, b.first.size(), b.first) == 0) {hit = true; break;}
        for(const auto &kv : g_notrun)
            if(kv.first.compare(0, b.first.size(), b.first) == 0) {hit = true; break;}
        if(!hit) {std::printf("cofactor: BAR WITHOUT ROW: %s (the check did not run)\n", b.first.c_str()); fail++;}
    }
#ifdef FWD_ONLY
    const char *rev = "SKIPPED";
#elif defined(COFACTOR_DUAL_AD)
    const char *rev = "unavailable (Dual backend, forward only)";
#else
    const char *rev = "run";
#endif
    std::printf("cofactor %s: %d PASS, %d FAIL, %d NOT RUN, %d rows without bar, %ld records excluded, reverse mode %s\n",
                label.c_str(), pass, fail, (int)g_notrun.size(), unbarred, excl, rev);
#ifdef FWD_ONLY
    return fail ? 1 : 2;
#else
    return fail ? 1 : (g_notrun.empty() ? 0 : 2);
#endif
}
#endif
