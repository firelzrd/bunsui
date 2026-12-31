// on the GPUs: every byte arrives, order is kept, background gives way, and the speeds. usage: gpu [quick]
#include "bunsui.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
using namespace bunsui;
using clk = std::chrono::steady_clock;

static double us(clk::time_point a) {
    return std::chrono::duration<double, std::micro>(clk::now() - a).count();
}

static double med(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

#define C(x)                                                                                                           \
    do {                                                                                                               \
        cudaError_t err_ = (x);                                                                                        \
        if (err_) {                                                                                                    \
            printf("%s: %s\n", #x, cudaGetErrorString(err_));                                                          \
            exit(1);                                                                                                   \
        }                                                                                                              \
    } while (0)
static int bad = 0;

static void ck(bool ok, const char * s) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", s);
    bad += !ok;
    fflush(stdout);
}

int main() {
    int n;
    C(cudaGetDeviceCount(&n));
    std::vector<int> dev;
    for (int i = 0; i < n; ++i) {
        dev.push_back(i);
    }
    auto t0 = clk::now();
    Options o;
    o.log = true;
    Pool pool(dev, o);
    printf("start: %.0f ms\n", us(t0) / 1e3);
    o.relay = false;
    o.log = false;
    Pool direct(dev, o);
    const size_t MB = 1 << 20, H = 512 * MB, V = 256 * MB;
    char *host, *back;
    C(cudaMallocHost((void **)&host, H));
    C(cudaMallocHost((void **)&back, V));
    std::mt19937_64 g(7);
    for (size_t i = 0; i < H / 8; ++i) {
        ((uint64_t *)host)[i] = g();
    }
    std::vector<char *> mem(n);
    std::vector<cudaStream_t> st(n);
    for (int d : dev) {
        C(cudaSetDevice(d));
        C(cudaMalloc((void **)&mem[d], V));
        C(cudaStreamCreate(&st[d]));
    }
    { // chains of copies RAM -> a -> b -> RAM that never wait on the host in between, odd sizes and places, both
      // priorities
        bool ok = true;
        for (int r = 0; r < 400 && ok; ++r) {
            const size_t s = 1 + g() % (r % 3 ? 200000 : 20 * MB), o0 = g() % (H - s), o1 = g() % (V - s),
                         o2 = g() % (V - s), o3 = g() % (V - s);
            int a = g() % n, b = g() % n;
            if (a == b && o1 < o2 + s && o2 < o1 + s) {
                continue;
            }
            const auto pr = [&] {
                return g() % 2 ? Priority::Demand : Priority::Background;
            };
            memset(back + o3, 0, s);
            Request q{mem[a] + o1, a, host + o0, RAM, s, pr()};
            Ticket t1 = pool.submit(q);
            pool.wait_on(st[a], a, t1);
            Request q2{mem[b] + o2, b, mem[a] + o1, a, s, pr(), true, st[a], a};
            Ticket t2 = pool.submit(q2);
            pool.wait_on(st[b], b, t2);
            Request q3{back + o3, RAM, mem[b] + o2, b, s, pr(), true, st[b], b};
            Ticket t3 = pool.submit(q3);
            if (g() % 2) {
                pool.wait(t3);
            } else {
                while (!pool.done(t3)) {
                    std::this_thread::yield();
                }
            }
            ok = !memcmp(back + o3, host + o0, s);
            if (!ok) {
                printf("size %zu via %d %d\n", s, a, b);
            }
        }
        ck(ok, "400 chains of copies: every byte equal");
    }
    {
        bool ok = true;
        for (int d : dev) {
            for (int r = 0; r < 20;
                 ++r) { // the copy starts after the work of the stream, and the stream goes on after the copy
                const size_t s = 8 * MB;
                C(cudaSetDevice(d));
                for (int k = 0; k < 20; ++k) {
                    C(cudaMemsetAsync(mem[d], k, V, st[d]));
                }
                C(cudaMemsetAsync(mem[d], r + 100, s, st[d]));
                Ticket t = pool.submit({back, RAM, mem[d], d, s, Priority::Demand, true, st[d], d});
                pool.wait_on(st[d], d, t);
                C(cudaMemsetAsync(mem[d], 1, s, st[d]));
                pool.wait(t);
                for (size_t i = 0; i < s; i += 997) {
                    ok &= back[i] == (char)(r + 100);
                }
                C(cudaStreamSynchronize(st[d]));
            }
        }
        ck(ok, "order with the work of a stream before and after");
    }
    {
        std::vector<char> heap(host, host + 20 * MB);
        bool ok = true;
        for (int d : dev) {
            pool.wait(pool.submit({mem[d], d, heap.data(), RAM, heap.size()}));
            pool.wait(pool.submit({back, RAM, mem[d], d, heap.size()}));
            ok &= !memcmp(back, heap.data(), heap.size());
        }
        ck(ok, "host memory that is not pinned");
    }
    if (n > 1) {
        bool ok = true;
        const auto rs = pool.routes();
        for (auto & a : rs) {
            for (auto & b : rs) {
                if (a.relayed && !b.relayed && a.src == b.src && a.dst != b.dst && b.dst == a.via) {
                    ok &= a.gb_per_s < 1.1 * b.gb_per_s;
                }
            }
        }
        ck(ok, "no relay from the host is faster than the link it uses");
    }
    {
        bool ok = false;
        try {
            pool.submit({mem[0], n + 3, host, RAM, 5});
        } catch (const std::exception &) {
            ok = true;
        }
        ck(ok, "an unknown device is refused");
        pool.wait(pool.submit({mem[0], 0, host, RAM, 0}));
        ck(true, "a copy of no size");
    }
    const size_t E = 3670016;
    const auto bench = [&](const char * name, std::vector<std::array<int, 3>> w) { // {src, dst, experts}
        double r[2];
        int i = 0;
        for (Pool * p : {&direct, &pool}) {
            std::vector<double> t;
            size_t all = 0;
            for (int k = 0; k < 40; ++k) {
                std::vector<Ticket> ts;
                all = 0;
                auto a = clk::now();
                for (int e = 0; e < 16; ++e) {
                    for (auto & x : w) {
                        if (e < x[2]) {
                            const size_t off = (k % 4 * 16 + e) * E % (V - E),
                                         h = ((x[0] + x[1] + 2) * 64 + k % 4 * 16 + e) * E % (H - E);
                            ts.push_back(p->submit({x[1] == RAM ? back + off : mem[x[1]] + off, x[1],
                                                    x[0] == RAM ? host + h : mem[x[0]] + off, x[0], E}));
                            all += E;
                        }
                    }
                }
                for (auto & q : ts) {
                    p->wait(q);
                }
                t.push_back(us(a));
            }
            r[i++] = med(t);
            if (i == 2) {
                printf("%-46s direct %8.0f us  pool %8.0f us (%5.1f GB/s)  %.2fx\n", name, r[0], r[1], all / 1e3 / r[1],
                       r[0] / r[1]);
            }
        }
        fflush(stdout);
    };
    printf("one expert = 3.5 MB\n");
    bench("RAM -> GPU0, 1 expert", {{RAM, 0, 1}});
    bench("RAM -> GPU0, 4 experts", {{RAM, 0, 4}});
    if (n > 1) {
        bench("RAM -> GPU1, 1 expert", {{RAM, 1, 1}});
        bench("RAM -> GPU1, 4 experts", {{RAM, 1, 4}});
        bench("GPU0 -> RAM, 4 experts", {{0, RAM, 4}});
        bench("GPU1 -> RAM, 4 experts", {{1, RAM, 4}});
        bench("4 to each GPU", {{RAM, 0, 4}, {RAM, 1, 4}});
        bench("8 to GPU0 and 2 to GPU1", {{RAM, 0, 8}, {RAM, 1, 2}});
        bench("1 to each GPU", {{RAM, 0, 1}, {RAM, 1, 1}});
        bench("4 to GPU1 while 4 leave it", {{RAM, 1, 4}, {1, RAM, 4}});
    }
    for (int d : dev) { // a demand copy while the background is full
        const auto lat = [&] {
            std::vector<double> v;
            for (int i = 0; i < 40; ++i) {
                auto a = clk::now();
                pool.wait(pool.submit({mem[d], d, host + i * E, RAM, E}));
                v.push_back(us(a));
                std::this_thread::sleep_for(std::chrono::microseconds(500));
            }
            return med(v);
        };
        const double idle = lat();
        auto a = clk::now();
        Ticket b = pool.submit({mem[d] + 64 * MB, d, host + 200 * MB, RAM, 190 * MB, Priority::Background});
        const double busy = lat();
        const bool still = !pool.done(b);
        while (!pool.done(b)) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        const double tb = us(a);
        std::vector<char> x(190 * MB);
        C(cudaSetDevice(d));
        C(cudaMemcpy(x.data(), mem[d] + 64 * MB, x.size(), cudaMemcpyDeviceToHost));
        printf("GPU%d: a demand copy takes %.0f us, %.0f us next to a background copy of 190 MB (%s at the end, %.0f "
               "ms in all)\n",
               d, idle, busy, still ? "still running" : "ended before", tb / 1e3);
        ck(!memcmp(x.data(), host + 200 * MB, x.size()), "the background copy is complete");
    }
    printf(bad ? "%d FAILED\n" : "gpu: all passed\n", bad);
    return bad != 0;
}
