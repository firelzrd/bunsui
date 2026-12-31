// bunsui: copies between RAM and GPUs over all the links there are.
// The caller names the source and the destination, the pool chooses the routes and divides the data among them:
// RAM -> GPU1 takes the own link of GPU1 and, at the same time, the link of GPU0 and the connection between the two
// (NVLink).
//
// Host memory should be pinned, other host memory only takes the direct route.
// Not for use within a CUDA graph capture: take plan() there.
#pragma once
#include <cstddef>
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <vector>

namespace bunsui {

constexpr int RAM = -1; // a place is a CUDA device number or RAM

enum class Priority {
    Demand,     // needed now, issued within submit
    Background, // in small pieces while the links are idle, until somebody waits for it: then the rest is issued at
                // once
};

struct Request {
    void * dst;
    int dst_place;
    const void * src;
    int src_place;
    size_t size;
    Priority priority = Priority::Demand;
    bool has_after = false; // start after the work that is on this stream now
    cudaStream_t after = nullptr;
    int after_device = 0; // the device of that stream
};

// one part of a copy, for callers that issue the copies themselves (e.g. kernels in a CUDA graph)
struct Part {
    int via; // the device whose link to the host is used: the own device of the direct route, or the one that relays
    size_t offset;
    size_t size;
};

struct Options {
    bool relay = true;              // false: only direct routes
    size_t piece = 1024 * 1024;     // of the background copies, a demand copy waits for at most two of them per link
    size_t ring = 16 * 1024 * 1024; // staging memory on each relaying device, per direction
    bool share = true; // know of the copies of other pools, also those of other processes of this user (/dev/shm)
    bool log = false;
};

struct RouteInfo {
    int src, dst, via;
    bool relayed; // through memory of the device `via`
    double gb_per_s, latency_us;
};

struct TicketState;
using Ticket = std::shared_ptr<TicketState>;

class Pool {
public:
    explicit Pool(const std::vector<int> & devices,
                  const Options & options = {}); // measures the links, a fraction of a second
    ~Pool();                                     // finishes all copies
    Pool(const Pool &) = delete;
    Pool & operator=(const Pool &) = delete;

    Ticket submit(const Request & r);
    void wait_on(cudaStream_t stream, int device, const Ticket & t); // the stream waits, the caller does not
    void wait(const Ticket & t);                                     // the caller waits
    bool done(const Ticket & t);

    std::vector<Part> plan(int src_place, int dst_place, size_t size) const; // the division for idle links
    std::vector<RouteInfo> routes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace bunsui

// the same for C and Python. Functions return 0, or -1 with the reason in bunsui_error()
extern "C" {
const char * bunsui_error(void);
void * bunsui_create(const int * devices, int n, int relay);
void bunsui_destroy(void * pool);
// after: a cudaStream_t whose present work comes first; ignored if after_device < 0. Returns a ticket, NULL on failure
void * bunsui_submit(void * pool, void * dst, int dst_place, const void * src, int src_place, size_t size,
                     int background, void * after, int after_device);
int bunsui_wait_on(void * pool, void * stream, int device, void * ticket);
int bunsui_wait(void * pool, void * ticket);
int bunsui_done(void * pool, void * ticket); // 1, 0, or -1
void bunsui_release(void * ticket);
int bunsui_plan(void * pool, int src_place, int dst_place, size_t size, int max, int * via, size_t * offset,
                size_t * part); // number of parts
int bunsui_describe(void * pool, char * text, size_t max);
}
