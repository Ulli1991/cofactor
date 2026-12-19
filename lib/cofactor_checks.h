// Single-header check and report library for cofactor harnesses (C++14, no dependencies).
// Environment: COFACTOR_BARS = path to bars.txt; COFACTOR_CONFIGS = ':'-separated config names of the check (set by
// the cofactor CLI; when present, an @tag that matches none of them is an error).
// bars.txt lines: "<threshold> [@tag] <row-name prefix>"   a bar (threshold finite and >= 0)
//                 "info [@tag] <row-name prefix>"          rows reported but deliberately not judged
//                 "# ..." comments and blank lines. Anything else is an error: a bar that does not parse is never skipped.
// The verdict is strict: a missing, empty or malformed bars file gives no verdict (cofactor_report() returns 4); a row
// without a bar, a negative or NaN error value, a bar without its row, or a run in which no row was judged is a FAIL.
// Compile with -DFWD_ONLY when reverse mode cannot be built: cofactor_report() notes it and returns 2 (incomplete).
#ifndef COFACTOR_CHECKS_H
#define COFACTOR_CHECKS_H
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

struct Stat { long n = 0; double max = 0; std::string where; long order = 0; };
static std::map<std::string, Stat> g_stat;
static long g_order = 0;

static inline void rec(const std::string &q, double err, const std::string &where)
{
    Stat &s = g_stat[q];
    if(s.n == 0) {s.order = g_order++;} /* rows are reported in the order they were first recorded */
    s.n++;
    if(std::isnan(s.max)) {return;}                     /* a NaN stays: later finite records never erase it */
    if(err < 0)                                         /* an error measure is >= 0: a negative one (forgotten fabs) */
    {                                                   /* would pass every bar, so it is recorded as NaN (fails)    */
        char buf[64]; std::snprintf(buf, sizeof(buf), " [negative error value %.3e: missing fabs?]", err);
        s.max = NAN; s.where = where + buf; return;
    }
    if(!(err <= s.max) || s.n == 1) {s.max = err; s.where = where;} /* NaN is always recorded as the worst */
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

/* bars: threshold per row-name prefix; info: row-name prefixes that are reported but not judged */
static std::vector<std::pair<std::string, double>> g_bars;
static std::vector<std::string> g_info;
static int g_bars_state = 0; /* 0: load_bars() never called, 1: loaded, -1: missing, empty or malformed (no verdict) */
static std::string g_bars_path;
static inline bool tag_matches_cfg(const std::string &cfg, const std::string &tag)
{
    if(tag.empty()) {return false;}
    if(cfg == tag) {return true;}
    std::string padded_cfg = "_" + cfg + "_";
    std::string padded_tag = "_" + tag + "_";
    return padded_cfg.find(padded_tag) != std::string::npos;
}
/* Reads the bars file for config cfg. Returns false, prints every problem as "cofactor: BARS ERROR: <file>:<line>: ..."
   and blocks the verdict (cofactor_report() then returns 4) if the file is missing, holds no bar at all, or has a line
   that is neither a bar, an info line, a comment nor blank. Nothing is skipped silently. */
static inline bool load_bars(const char *path, const std::string &cfg)
{
    g_bars.clear(); g_info.clear(); g_bars_state = -1; g_bars_path = path ? path : "";
    std::ifstream in(g_bars_path.c_str());
    if(!in.is_open()) {std::printf("cofactor: BARS ERROR: %s: cannot open the bars file\n", g_bars_path.c_str()); return false;}
    std::vector<std::string> known_cfgs; /* all configs of the check, when the CLI tells us */
    if(const char *cc = std::getenv("COFACTOR_CONFIGS"))
    {
        std::string all(cc), one;
        for(std::size_t i = 0; i <= all.size(); i++)
        {
            if(i == all.size() || all[i] == ':') {if(!one.empty()) {known_cfgs.push_back(one);} one.clear();}
            else {one += all[i];}
        }
    }
    std::string raw; int lineno = 0, nerr = 0, nbars_file = 0;
    auto err = [&](const std::string &what)
    {
        std::printf("cofactor: BARS ERROR: %s:%d: %s: '%s'\n", g_bars_path.c_str(), lineno, what.c_str(), raw.c_str()); nerr++;
    };
    while(std::getline(in, raw))
    {
        lineno++;
        while(!raw.empty() && (raw.back() == '\r' || raw.back() == '\n' || raw.back() == ' ' || raw.back() == '\t')) {raw.pop_back();}
        std::size_t pos = 0;
        while(pos < raw.size() && (raw[pos] == ' ' || raw[pos] == '\t')) {pos++;}
        if(pos >= raw.size() || raw[pos] == '#') {continue;}
        std::size_t tok_end = pos;
        while(tok_end < raw.size() && raw[tok_end] != ' ' && raw[tok_end] != '\t') {tok_end++;}
        const std::string tok = raw.substr(pos, tok_end - pos);
        const bool is_info = (tok == "info");
        double t = 0;
        if(!is_info)
        {
            /* the whole first word must be a plain finite number >= 0 (strtod alone would accept "inf", "nan", "1e-12bad") */
            char *e = nullptr;
            const bool numeric_start = (tok[0] >= '0' && tok[0] <= '9') || tok[0] == '.' || tok[0] == '+' || tok[0] == '-';
            t = numeric_start ? std::strtod(tok.c_str(), &e) : 0;
            if(!numeric_start || e == tok.c_str() || *e != '\0' || !std::isfinite(t))
            {
                err("not a bar line (expected '<threshold> [@tag] <row-name prefix>', 'info [@tag] <row-name prefix>' or a '#' comment)");
                continue;
            }
            if(t < 0) {err("negative threshold (no error value can pass it)"); continue;}
            nbars_file++;
        }
        pos = tok_end;
        while(pos < raw.size() && (raw[pos] == ' ' || raw[pos] == '\t')) {pos++;}
        bool active = true;
        if(pos < raw.size() && raw[pos] == '@')
        {
            std::size_t te = pos + 1;
            while(te < raw.size() && raw[te] != ' ' && raw[te] != '\t') {te++;}
            const std::string tag = raw.substr(pos + 1, te - pos - 1);
            pos = te;
            while(pos < raw.size() && (raw[pos] == ' ' || raw[pos] == '\t')) {pos++;}
            if(tag.empty()) {err("empty @tag"); continue;}
            if(!known_cfgs.empty())
            {
                bool any = false;
                for(const auto &k : known_cfgs) {if(tag_matches_cfg(k, tag)) {any = true; break;}}
                if(!any) {err("@" + tag + " matches none of this check's configs (" + std::string(std::getenv("COFACTOR_CONFIGS")) + ")"); continue;}
            }
            active = tag_matches_cfg(cfg, tag);
        }
        const std::string p = raw.substr(pos);
        if(p.empty()) {err("no row-name prefix after the threshold"); continue;}
        if(!active) {continue;}
        bool dup = false;
        for(const auto &b : g_bars) {if(b.first == p) {dup = true;}}
        for(const auto &i : g_info) {if(i == p) {dup = true;}}
        if(dup) {err("second bar or info line for the same row-name prefix in this config"); continue;}
        if(is_info) {g_info.push_back(p);} else {g_bars.push_back({p, t});}
    }
    if(nerr == 0 && nbars_file == 0)
    {
        std::printf("cofactor: BARS ERROR: %s: the file contains no bar: nothing could be judged\n", g_bars_path.c_str()); nerr++;
    }
    if(nerr) {g_bars.clear(); g_info.clear(); return false;}
    g_bars_state = 1;
    return true;
}
static inline bool is_info_row(const std::string &row)
{
    for(const auto &i : g_info) {if(row.compare(0, i.size(), i) == 0) {return true;}}
    return false;
}
static inline const std::pair<std::string, double> *bar_for(const std::string &row)
{
    const std::pair<std::string, double> *best = nullptr;
    for(const auto &b : g_bars)
        if(row.compare(0, b.first.size(), b.first) == 0 && (!best || b.first.size() > best->first.size()))
            best = &b;
    return best;
}

/* Prints every recorded row against its bar (longest matching prefix), in the order the rows were first recorded.
   Every bar active for this config must match at least one row, so a check that did not run cannot pass silently; a
   row with neither a bar nor an 'info' line fails; a run in which no row was judged fails. Exclusions can be bounded in
   bars.txt via:
     - "<max_count> [@tag] EXCLUDED:" (or "EXCLUDED: <reason prefix>") to bound the excluded record count s.n <= max_count,
     - "<max_frac>  [@tag] EXCLUDED_FRACTION" to bound excluded / (max_evaluated_row_n + excluded) <= max_frac.
   Returns: 0 pass, 1 fail, 2 incomplete (forward-only build or rows declared not_run()), 4 no verdict (bars file missing,
   empty or malformed, or load_bars() never called). */
static inline int cofactor_report(const std::string &label)
{
    if(g_bars_state != 1)
    {
        std::printf("cofactor %s: NO VERDICT: %s (see the BARS ERROR lines above); %d rows were recorded and none was judged\n",
                    label.c_str(), g_bars_state == 0 ? "load_bars() was never called" : "the bars file is missing, empty or malformed",
                    (int)g_stat.size());
        return 4;
    }
#ifdef FWD_ONLY
    rec("REVERSE SKIPPED: forward-only build (reverse-mode rows absent)", 0, "");
#endif
    int pass = 0, fail = 0, unbarred = 0, info = 0; long excl = 0, max_eval_n = 0;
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
        sf.n = excl; sf.max = frac; sf.where = where_buf; sf.order = g_order++;
    }
    std::vector<const std::pair<const std::string, Stat> *> rows;
    for(const auto &kv : g_stat) {rows.push_back(&kv);}
    for(std::size_t i = 1; i < rows.size(); i++) /* insertion sort by first-recorded order (C++14, no <algorithm> needed) */
        for(std::size_t j = i; j > 0 && rows[j]->second.order < rows[j - 1]->second.order; j--) {std::swap(rows[j], rows[j - 1]);}
    for(const auto *kvp : rows)
    {
        const auto &kv = *kvp;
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
        else if(is_info_row(kv.first)) {v = "info (not judged)"; info++;}
        else {v = "FAIL (no bar: add a bar, or an 'info <row-name prefix>' line, to bars.txt)"; unbarred++; fail++;}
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
        if(!hit) {std::printf("cofactor: BAR WITHOUT ROW: %s (the check did not run) | FAIL\n", b.first.c_str()); fail++;}
    }
    if(pass + fail == 0 && g_notrun.empty())
    {
        std::printf("cofactor: NO ROW WAS JUDGED (no bar is active for this config and no row was recorded) | FAIL\n");
        fail++;
    }
#ifdef FWD_ONLY
    const char *rev = "SKIPPED";
#elif defined(COFACTOR_DUAL_AD)
    const char *rev = "unavailable (Dual backend, forward only)";
#else
    const char *rev = "run";
#endif
    std::printf("cofactor %s: %d PASS, %d FAIL, %d NOT RUN, %d rows without bar (counted as FAIL), %d info rows (not judged), "
                "%ld records excluded, reverse mode %s\n",
                label.c_str(), pass, fail, (int)g_notrun.size(), unbarred, info, excl, rev);
#ifdef FWD_ONLY
    return fail ? 1 : 2;
#else
    return fail ? 1 : (g_notrun.empty() ? 0 : 2);
#endif
}
#endif
