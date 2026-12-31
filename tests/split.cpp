// the division of the data, without a GPU
#include "bunsui_split.h"
#include <cmath>
#include <cstdio>
#include <random>
using namespace bunsui;

int main() {
    int bad = 0;
    const auto ck = [&](bool ok, const char * s) {
        if (!ok) {
            printf("FAIL %s\n", s);
            bad++;
        }
    };
    const size_t MB = 1 << 20;
    auto p = split(100 * MB, {{3000, 0, 0}, {11900, 0, 0}});
    ck(std::fabs(p[0] / (100.0 * MB) - 3.0 / 14.9) < 1e-3, "idle links divide by speed");
    {
        const double S = 3.67e6;
        p = split(4 * S, {{3000, 0, 0}, {11900, 0, 4 * S / 11900}});
        ck(std::fabs(p[0] / (4 * S) - .403) < .003, "40% direct when GPU0 wants as much");
    }
    p = split(4096, {{3000, 10, 0}, {11900, 35, 0}});
    ck(p[0] == 4096 && p[1] == 0, "small copies stay on the direct link");
    p = split(MB, {{3000, 10, 5000}, {11900, 35, 0}});
    ck(p[1] == MB, "a busy link gets nothing");
    p = split(4 * MB, {{12000, 0, 0, 1e5, 1}});
    ck(p[0] == 4 * MB, "one route");
    p = split(100 * MB, {{3000, 0, 0}, {12000, 0, 0, 1e6, 1}});
    ck(std::fabs(p[0] / (100.0 * MB) - 3.0 / 9) < 1e-3, "a link that another process uses counts half");
    p = split(100 * MB, {{3000, 0, 0}, {12000, 0, 0, 1e6, 3}});
    ck(std::fabs(p[0] / (100.0 * MB) - .5) < 1e-3, "and a quarter with three others");
    {
        const RouteState a{12000, 0, 0, 1000, 1};
        ck(std::fabs(a.end(12e6) - 2000) < 1e-6 && std::fabs(a.end(24e6) - 3000) < 1e-6 &&
               std::fabs(a.bytes(3000) - 24e6) < 1,
           "alone again once the other one is done");
    }
    std::mt19937_64 g(1);
    const auto u = [&](double a, double b) {
        return a + (b - a) * (g() % 1000003) / 1000003.0;
    };
    for (int i = 0; i < 200000; ++i) {
        std::vector<RouteState> r(1 + g() % 4);
        for (auto & x : r) {
            x = {u(1000, 40000), u(0, 60), g() % 2 ? 0 : u(0, 3000)};
            if (g() % 3 == 0) {
                x.others = u(0, 3000);
                x.n_others = 1 + g() % 3;
            }
        }
        const size_t n = 1 + g() % (g() % 2 ? 100000 : 40 * MB);
        p = split(n, r);
        size_t sum = 0;
        double end = 0, best = 1e300;
        int odd = 0;
        for (size_t k = 0; k < r.size(); ++k) {
            sum += p[k];
            odd += p[k] % 4096 != 0;
            if (p[k]) {
                end = std::max(end, r[k].end(p[k]));
            }
            best = std::min(best, r[k].end(n));
        }
        if (sum != n || odd > 1 || end > best + 4 * 4 * 4096 / 1000.0 + 1) {
            ck(false, "random case: sum, alignment or slower than one route");
            break;
        }
    }
    printf(bad ? "%d failed\n" : "split: all passed\n", bad);
    return bad != 0;
}
