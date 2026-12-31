// How an amount of data is divided among routes so that all of them end together. No CUDA in here.
#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

namespace bunsui {

struct RouteState {
    double speed;      // bytes per us
    double latency;    // us, for a transfer of no size
    double backlog;    // us until the link of the route is free of the own copies, they run one after the other
    double others = 0; // us of work of other processes on the link, it runs next to the own copies
    int n_others = 0;  // number of these processes, each gets the same share

    double start() const { return backlog + latency; }

    // us from the start until the others are done, if the own copy takes that long
    double shared() const { return n_others > 0 ? others * (n_others + 1) / n_others : 0; }

    double end(double size) const {
        const double alone = size / speed;
        return start() + std::min(alone * (n_others + 1), alone + others);
    }

    double bytes(double until) const { // the size with this end
        const double t = until - start();
        return t <= 0 ? 0 : speed * (t < shared() ? t / (n_others + 1) : t - others);
    }
};

// bytes per route, 0 for the routes that would not help. All parts are multiples of `align` except the last one that is
// not 0. parts smaller than `min_part` are not worth an event and go to the other routes
inline std::vector<size_t> split(size_t size, const std::vector<RouteState> & r, size_t align = 4096,
                                 size_t min_part = 64 * 1024) {
    std::vector<size_t> res(r.size(), 0);
    std::vector<char> on(r.size(), 0);
    // the fastest route alone
    double alone = 1e300;
    size_t one = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        on[i] = r[i].speed > 0;
        if (on[i] && r[i].end(size) < alone) {
            alone = r[i].end(size);
            one = i;
        }
    }
    if (alone == 1e300 || size == 0) {
        return res;
    }
    std::vector<double> part(r.size());
    while (true) {
        // the end at which the sum of the parts is the size
        double lo = 0, hi = 1e300;
        for (size_t i = 0; i < r.size(); ++i) {
            if (on[i]) {
                hi = std::min(hi, r[i].end(size));
            }
        }
        for (int k = 0; k < 50 && hi - lo > 1e-3; ++k) {
            const double t = (lo + hi) / 2;
            double sum = 0;
            for (size_t i = 0; i < r.size(); ++i) {
                sum += on[i] ? r[i].bytes(t) : 0;
            }
            (sum < size ? lo : hi) = t;
        }
        size_t n = 0, least = 0;
        for (size_t i = 0; i < r.size(); ++i) {
            part[i] = on[i] ? r[i].bytes(hi) : 0;
            if (part[i] > 0 && (n++ == 0 || part[i] < part[least])) {
                least = i;
            }
        }
        if (n > 1 && part[least] < (double)min_part) {
            on[least] = 0;
            continue;
        }
        break;
    }
    size_t left = size, last = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        if (part[i] > part[last]) {
            last = i;
        }
        res[i] = std::min(left, (size_t)part[i] / align * align);
        left -= res[i];
    }
    // the rest of the rounding, so that only one part has an odd size: the last one that is used
    for (size_t i = 0; i < r.size(); ++i) {
        if (res[i] > 0) {
            last = i;
        }
    }
    res[last] += left;
    // without the parts that were too small, one route alone may be faster
    double end = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        if (res[i] > 0) {
            end = std::max(end, r[i].end(res[i]));
        }
    }
    if (alone <= end) {
        std::fill(res.begin(), res.end(), 0);
        res[one] = size;
    }
    return res;
}

} // namespace bunsui
