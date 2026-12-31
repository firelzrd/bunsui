// two processes at once, each with a pool: every byte arrives, and the time with and without knowledge of each other
#include "bunsui.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
using namespace bunsui;
using clk = std::chrono::steady_clock;

#define C(x)                                                                                                           \
    do {                                                                                                               \
        cudaError_t err_ = (x);                                                                                        \
        if (err_) {                                                                                                    \
            fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(err_));                                                 \
            exit(1);                                                                                                   \
        }                                                                                                              \
    } while (0)

static double now_ms() {
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// copies blocks to one GPU from the start on, for some time
static int work(int to, bool background, double start) {
    const size_t size = 3670016, n = 32;
    int count = 0;
    C(cudaGetDeviceCount(&count));
    std::vector<int> dev;
    for (int i = 0; i < count; ++i) {
        dev.push_back(i);
    }
    char *host, *mem, *back;
    C(cudaMallocHost((void **)&host, n * size));
    C(cudaMallocHost((void **)&back, n * size));
    std::mt19937_64 g(to + 1);
    for (size_t i = 0; i < n * size / 8; ++i) {
        ((uint64_t *)host)[i] = g();
    }
    C(cudaSetDevice(to));
    C(cudaMalloc((void **)&mem, n * size));
    C(cudaMemset(mem, 0, n * size));
    Pool pool(dev);
    if (now_ms() > start) {
        fprintf(stderr, "late by %.0f ms\n", now_ms() - start);
        return 1;
    }
    while (now_ms() < start) {
    }
    std::vector<double> t;
    size_t k = 0;
    while (now_ms() < start + 1500) {
        const double t0 = now_ms();
        Request r{mem + k % n * size, to, host + k % n * size, RAM, size};
        r.priority = background ? Priority::Background : Priority::Demand;
        const Ticket c = pool.submit(r);
        if (background) { // nobody waits for it in the end, or it would be urgent
            while (!pool.done(c)) {
                usleep(20);
            }
        } else {
            pool.wait(c);
        }
        t.push_back(now_ms() - t0);
        k++;
    }
    const double all = now_ms() - start;
    C(cudaMemcpy(back, mem, n * size, cudaMemcpyDeviceToHost));
    if (memcmp(back, host, std::min(k, n) * size)) {
        fprintf(stderr, "wrong bytes\n");
        return 1;
    }
    std::sort(t.begin(), t.end());
    printf("  to GPU%d %-10s %6.0f us per block (median), %5.1f GB/s\n", to, background ? "background" : "demand",
           t[t.size() / 2] * 1e3, k * size / all / 1e6);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc == 4) {
        return work(atoi(argv[1]), atoi(argv[2]), atof(argv[3]));
    }
    int bad = 0;
    const char * cases[][4] = {{"0", "0", "0", "0"}, {"0", "0", "1", "0"}, {"1", "0", "1", "0"}, {"0", "0", "1", "1"}};
    for (const auto & c : cases) {
        for (const char * share : {"0", "1"}) {
            setenv("BUNSUI_SHARE", share, 1);
            printf("%s\n", *share == '1' ? "sharing" : "not sharing");
            fflush(stdout);
            const std::string start = std::to_string(now_ms() + 4000);
            pid_t p[2];
            for (int i = 0; i < 2; ++i) {
                p[i] = fork();
                if (p[i] == 0) {
                    execl("/proc/self/exe", argv[0], c[2 * i], c[2 * i + 1], start.c_str(), (char *)nullptr);
                    _exit(1);
                }
            }
            for (pid_t x : p) {
                int st = 0;
                waitpid(x, &st, 0);
                bad += st != 0;
            }
        }
    }
    printf(bad ? "%d failed\n" : "processes: all passed\n", bad);
    return bad != 0;
}
