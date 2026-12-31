// a pool leaves no CUDA error behind that the caller would take for one of its own, e.g. in cudaGetLastError() after a
// kernel launch
#include "bunsui.h"
#include <cstdio>
#include <vector>
using namespace bunsui;

static int bad = 0;

static void clean(const char * after) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        printf("left after %s: %s\n", after, cudaGetErrorString(e));
        bad++;
    }
}

int main() {
    int n = 0;
    cudaGetDeviceCount(&n);
    std::vector<int> dev;
    for (int a = 0; a < n; ++a) {
        dev.push_back(a);
        // the caller has enabled the access before
        for (int b = 0; b < n; ++b) {
            int can = 0;
            if (a != b && cudaDeviceCanAccessPeer(&can, a, b) == cudaSuccess && can) {
                cudaSetDevice(a);
                cudaDeviceEnablePeerAccess(b, 0);
            }
        }
    }
    clean("the start");
    const size_t size = 64 << 20;
    Pool pool(dev);
    clean("Pool()");
    char * host = nullptr;
    cudaMallocHost((void **)&host, size);
    for (int d : dev) {
        char * mem = nullptr;
        cudaSetDevice(d);
        cudaMalloc((void **)&mem, size);
        clean("the allocation");
        for (const Priority p : {Priority::Demand, Priority::Background}) {
            std::vector<Ticket> t;
            for (int i = 0; i < 8; ++i) { // most of them while others are under way
                Request r{mem + i * (size / 8), d, host + i * (size / 8), RAM, size / 8};
                r.priority = p;
                t.push_back(pool.submit(r));
                clean("submit()");
            }
            int early = 0;
            while (!pool.done(t.back())) {
                clean("done()");
                early++;
            }
            for (const Ticket & x : t) {
                pool.wait(x);
                clean("wait()");
            }
            printf("GPU%d: asked %d times too early\n", d, early);
        }
    }
    printf(bad ? "%d FAILED\n" : "errors: all passed\n", bad);
    return bad != 0;
}
