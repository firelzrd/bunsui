// How an amount of data is divided among routes so that all of them end together. No CUDA in here.
#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

namespace bunsui {

struct RouteState {
    double speed;   // bytes per us
    double latency; // us, for a transfer of no size
    double backlog; // us until the link of the route is free
};

// bytes per route, 0 for the routes that would not help. All parts are multiples of `align` except the last one that is
// not 0. parts smaller than `min_part` are not worth an event and go to the other routes
inline std::vector<size_t> split(size_t size, const std::vector<RouteState> & r, size_t align = 4096,
                                 size_t min_part = 64 * 1024) {
    std::vector<size_t> res(r.size(), 0);
    std::vector<char> on(r.size(), 0);
    bool any = false;
    for (size_t i = 0; i < r.size(); ++i) {
        on[i] = r[i].speed > 0;
        any |= on[i];
    }
    if (!any || size == 0) {
        return res;
    }
    const auto start = [&](size_t i) {
        return r[i].backlog + r[i].latency;
    };
    std::vector<double> part(r.size());
    while (true) {
        // the end T with sum of speed*(T - start) = size, over the routes that start before T
        std::vector<size_t> o;
        for (size_t i = 0; i < r.size(); ++i) {
            if (on[i]) {
                o.push_back(i);
            }
        }
        std::sort(o.begin(), o.end(),
                  [&](size_t a, size_t b) { return start(a) != start(b) ? start(a) < start(b) : a < b; });
        double b = 0, bs = 0, T = 0;
        for (size_t k = 0; k < o.size(); ++k) {
            b += r[o[k]].speed;
            bs += r[o[k]].speed * start(o[k]);
            T = (size + bs) / b;
            if (k + 1 == o.size() || T <= start(o[k + 1])) {
                break;
            }
        }
        size_t n = 0, least = o[0];
        std::fill(part.begin(), part.end(), 0.0);
        for (size_t i : o) {
            part[i] = std::max(0.0, r[i].speed * (T - start(i)));
            if (part[i] > 0) {
                if (n++ == 0 || part[i] < part[least]) {
                    least = i;
                }
            }
        }
        if (n > 1 && part[least] < (double)min_part) {
            on[least] = 0;
            continue;
        }
        break;
    }
    size_t left = size, big = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        if (part[i] > part[big]) {
            big = i;
        }
        res[i] = std::min(left, (size_t)part[i] / align * align);
        left -= res[i];
    }
    // the rest of the rounding, so that only one part has an odd size: the last one that is used
    size_t last = big;
    for (size_t i = 0; i < r.size(); ++i) {
        if (res[i] > 0) {
            last = i;
        }
    }
    res[last] += left;
    // without the parts that were too small, one route alone may be faster
    double end = 0, alone = 1e300;
    size_t one = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        if (r[i].speed <= 0) {
            continue;
        }
        if (res[i] > 0) {
            end = std::max(end, start(i) + res[i] / r[i].speed);
        }
        if (start(i) + size / r[i].speed < alone) {
            alone = start(i) + size / r[i].speed;
            one = i;
        }
    }
    if (alone <= end) {
        std::fill(res.begin(), res.end(), 0);
        res[one] = size;
    }
    return res;
}

} // namespace bunsui
