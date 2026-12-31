#include "bunsui.h"
#include "bunsui_board.h"
#include "bunsui_split.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace bunsui {

// CUDA keeps an error until somebody asks for it. One that is handled here must not turn up in the cudaGetLastError()
// of the caller
static cudaError_t quiet(cudaError_t e) {
    if (e != cudaSuccess) {
        cudaGetLastError();
    }
    return e;
}

static void check(cudaError_t e, const char * what) {
    if (quiet(e) != cudaSuccess) {
        throw std::runtime_error(std::string("bunsui: ") + what + ": " + cudaGetErrorString(e));
    }
}

#define CK(x) check((x), #x)

using clk = std::chrono::steady_clock;

static double now_us() {
    return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count();
}

struct DeviceScope { // the current device of the calling thread is as before afterwards
    int prev = 0;

    DeviceScope() { cudaGetDevice(&prev); }

    ~DeviceScope() { cudaSetDevice(prev); }
};

// events of one device, taken again once nobody can wait for them any more
struct Events {
    std::mutex m;
    std::vector<std::vector<cudaEvent_t>> free;

    cudaEvent_t get(int dev) {
        {
            std::lock_guard<std::mutex> l(m);
            if (!free[dev].empty()) {
                cudaEvent_t e = free[dev].back();
                free[dev].pop_back();
                return e;
            }
        }
        CK(cudaSetDevice(dev));
        cudaEvent_t e;
        CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        return e;
    }

    void put(int dev, cudaEvent_t e) {
        std::lock_guard<std::mutex> l(m);
        free[dev].push_back(e);
    }

    ~Events() {
        for (auto & v : free) {
            for (cudaEvent_t e : v) {
                cudaEventDestroy(e);
            }
        }
    }
};

struct Event { // shared, returned to the pool with its last user
    std::shared_ptr<Events> home;
    int dev;
    cudaEvent_t e;

    Event(std::shared_ptr<Events> h, int d) : home(std::move(h)), dev(d), e(home->get(d)) {}

    ~Event() { home->put(dev, e); }
};

using EventPtr = std::shared_ptr<Event>;

struct TicketState {
    Request req;
    EventPtr after;             // what the copy has to wait for
    size_t issued = 0;          // background: bytes handed to the links so far
    std::vector<EventPtr> ends; // of the parts
};

struct Link {                   // of one device with the host, one direction
    uint64_t key = 0;           // the same in all processes
    double free_at = 0;         // estimate, us
    double work_at[2] = {0, 0}; // as free_at, had the link no other pools: demand, background. This is what they see
    std::deque<std::pair<EventPtr, bool>> open; // ends of the copies on it, and whether they belong to the background
    std::vector<cudaStream_t> streams; // 0: copies that wait for nothing, the others in turn, so that a waiting copy
                                       // does not hold up the rest
    size_t turn = 0;
};

struct Route {
    int via;
    bool relayed;
    double speed, latency;
}; // speed in bytes per us

struct Ring {
    char * mem = nullptr;
    size_t slot = 512 * 1024, n = 0, turn = 0;
    std::vector<EventPtr> busy;
    std::vector<cudaStream_t> out;
};

struct Pool::Impl {
    Options opt;
    std::vector<int> devs;
    int n_all = 0;
    std::shared_ptr<Events> events = std::make_shared<Events>();
    mutable std::mutex m;
    std::condition_variable cv;
    std::vector<Link> links[2]; // [0]: from the host, [1]: to the host; by device
    std::vector<Ring> rings[2];
    std::vector<cudaStream_t> peer;           // [src*n + dst] copies between or within devices
    std::vector<std::vector<Route>> route[2]; // host routes by direction and device

    struct PeerInfo {
        bool ok = false;
        double speed = 0, latency = 0;
    };

    std::vector<PeerInfo> peers;
    std::unique_ptr<Board> board; // NULL: the pool does not know of the others
    std::deque<Ticket> background;
    std::thread worker;
    bool stop = false;
    std::string failed;

    bool has(int d) const { return std::find(devs.begin(), devs.end(), d) != devs.end(); }

    cudaStream_t new_stream(int d) {
        CK(cudaSetDevice(d));
        cudaStream_t s;
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        return s;
    }

    EventPtr record(int dev, cudaStream_t s) {
        auto e = std::make_shared<Event>(events, dev);
        CK(cudaEventRecord(e->e, s));
        return e;
    }

    int dir_of(const Link & l) const { return &l >= links[1].data() && &l < links[1].data() + links[1].size(); }

    Load others(const Link & l, bool bg) const {
        return board ? board->others(l.key, dir_of(l), bg, now_us()) : Load();
    }

    // us until the link is free. The estimate counts only while copies are really open
    double backlog(Link & l) {
        while (!l.open.empty() && quiet(cudaEventQuery(l.open.front().first->e)) == cudaSuccess) {
            l.open.pop_front();
        }
        if (l.open.empty()) {
            l.free_at = 0;
            if (l.work_at[0] != 0 || l.work_at[1] != 0) {
                l.work_at[0] = l.work_at[1] = 0;
                if (board) {
                    board->busy(l.key, dir_of(l), false, 0);
                    board->busy(l.key, dir_of(l), true, 0);
                }
            }
            return 0;
        }
        return std::max(1.0, l.free_at - now_us());
    }

    // one part over one route. dir 0: host to device `dev`, 1: device `dev` to host
    EventPtr issue(int dir, int dev, const Route & r, char * dst, const char * src, size_t size, const EventPtr & after,
                   bool bg) {
        Link & l = links[dir][r.via];
        const size_t k = after ? 1 + l.turn++ % (l.streams.size() - 1) : 0;
        cudaStream_t s = l.streams[k];
        const double q = backlog(l);
        CK(cudaSetDevice(r.via));
        EventPtr end;
        if (!r.relayed) {
            if (after) {
                CK(cudaStreamWaitEvent(s, after->e, 0));
            }
            CK(cudaMemcpyAsync(dst, src, size, dir ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, s));
            end = record(r.via, s);
        } else {
            Ring & g = rings[dir][r.via];
            if (!g.mem) {
                throw std::runtime_error("bunsui: no staging memory");
            }
            cudaStream_t o = g.out[k]; // s fills the ring, o empties it
            if (after) {
                CK(cudaStreamWaitEvent(s, after->e, 0));
            }
            for (size_t at = 0; at < size; at += g.slot) {
                const size_t c = std::min(g.slot, size - at), i = g.turn++ % g.n;
                char * b = g.mem + i * g.slot;
                if (g.busy[i]) {
                    CK(cudaStreamWaitEvent(s, g.busy[i]->e, 0));
                }
                if (dir == 0) {
                    CK(cudaMemcpyAsync(b, src + at, c, cudaMemcpyHostToDevice, s));
                } else {
                    CK(cudaMemcpyPeerAsync(b, r.via, src + at, dev, c, s));
                }
                EventPtr full = record(r.via, s);
                CK(cudaStreamWaitEvent(o, full->e, 0));
                if (dir == 0) {
                    CK(cudaMemcpyPeerAsync(dst + at, dev, b, r.via, c, o));
                } else {
                    CK(cudaMemcpyAsync(dst + at, b, c, cudaMemcpyDeviceToHost, o));
                }
                end = g.busy[i] = record(r.via, o);
            }
        }
        const Load load = others(l, false);
        const double now = now_us(), work = r.latency + size / r.speed;
        l.free_at = now + RouteState{r.speed, r.latency, q, load.us, load.n}.end(size);
        l.work_at[bg] = std::max(now, l.work_at[bg]) + work;
        if (board) {
            board->busy(l.key, dir, bg, l.work_at[bg]);
        }
        l.open.push_back({end, bg});
        return end;
    }

    static bool pinned(const void * p) {
        cudaPointerAttributes a = {};
        if (quiet(cudaPointerGetAttributes(&a, p)) != cudaSuccess) {
            return false;
        }
        return a.type == cudaMemoryTypeHost;
    }

    std::vector<Route> host_routes(const Request & r, int dir, int dev) const {
        auto v = route[dir][dev];
        if (!pinned(dir ? r.dst : r.src)) {
            v.resize(1); // the first one is direct
        }
        return v;
    }

    // everything that is not issued yet, at once
    void issue_rest(TicketState & t) {
        const Request & r = t.req;
        char * dst = (char *)r.dst + t.issued;
        const char * src = (const char *)r.src + t.issued;
        const size_t size = r.size - t.issued;
        t.issued = r.size;
        if (size == 0) {
            return;
        }
        if (r.src_place != RAM && r.dst_place != RAM) {
            cudaStream_t s = peer[r.src_place * n_all + r.dst_place];
            CK(cudaSetDevice(r.src_place));
            if (t.after) {
                CK(cudaStreamWaitEvent(s, t.after->e, 0));
            }
            if (r.src_place == r.dst_place) {
                CK(cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToDevice, s));
            } else {
                CK(cudaMemcpyPeerAsync(dst, r.dst_place, src, r.src_place, size, s));
            }
            t.ends.push_back(record(r.src_place, s));
            return;
        }
        const int dir = r.dst_place == RAM, dev = dir ? r.src_place : r.dst_place;
        const auto rs = host_routes(r, dir, dev);
        std::vector<RouteState> st;
        for (const Route & x : rs) {
            Link & l = links[dir][x.via];
            // their background copies give way, but not the pieces that are under way
            Load load = others(l, false);
            const Load pieces = others(l, true);
            load.us += pieces.us;
            load.n = std::max(load.n, pieces.n);
            st.push_back({x.speed, x.latency, backlog(l), load.us, load.n});
        }
        const auto part = split(size, st);
        size_t at = 0;
        for (size_t i = 0; i < rs.size(); ++i) {
            if (part[i]) {
                t.ends.push_back(issue(dir, dev, rs[i], dst + at, src + at, part[i], t.after, false));
                at += part[i];
            }
        }
    }

    // pieces of the background copies go to whichever link has room: that divides them by speed without a plan
    void work() {
        std::unique_lock<std::mutex> l(m);
        DeviceScope scope;
        while (true) {
            cv.wait(l, [&] { return stop || !background.empty(); });
            if (background.empty()) {
                return;
            }
            bool any = false;
            try {
                Ticket t = background.front();
                const Request & r = t->req;
                if (t->issued >= r.size) {
                    background.pop_front();
                    continue;
                }
                const bool ready = !t->after || quiet(cudaEventQuery(t->after->e)) ==
                                                    cudaSuccess; // a piece that waits would only block its link
                if (ready && r.src_place != RAM && r.dst_place != RAM) {
                    issue_rest(*t);
                    any = true;
                } else if (ready) {
                    const int dir = r.dst_place == RAM, dev = dir ? r.src_place : r.dst_place;
                    for (const Route & x : host_routes(r, dir, dev)) {
                        Link & k = links[dir][x.via];
                        backlog(k);
                        const bool demand =
                            others(k, false).n > 0 ||
                            std::any_of(k.open.begin(), k.open.end(), [](const auto & o) { return !o.second; });
                        if (demand || k.open.size() >= 2 || t->issued >= r.size) {
                            continue;
                        }
                        const size_t n = std::min(opt.piece, r.size - t->issued);
                        t->ends.push_back(issue(dir, dev, x, (char *)r.dst + t->issued, (const char *)r.src + t->issued,
                                                n, nullptr, true));
                        t->issued += n;
                        any = true;
                    }
                    if (t->ends.size() > 64) {
                        t->ends.erase(std::remove_if(t->ends.begin(), t->ends.end(),
                                                     [](const EventPtr & e) {
                                                         return quiet(cudaEventQuery(e->e)) == cudaSuccess;
                                                     }),
                                      t->ends.end());
                    }
                }
            } catch (const std::exception & e) {
                failed = e.what();
                background.clear();
            }
            if (!any && !background.empty()) {
                l.unlock();
                std::this_thread::sleep_for(std::chrono::microseconds(30));
                l.lock();
            } else {
                l.unlock();
                std::this_thread::yield();
                l.lock();
            }
        }
    }

    void need(const Ticket & t) { // somebody waits: no longer in the background
        if (!failed.empty()) {
            throw std::runtime_error(failed);
        }
        if (t->issued < t->req.size) {
            background.erase(std::remove(background.begin(), background.end(), t), background.end());
            issue_rest(*t);
        }
    }

    // best of some runs. The first ones wake the links up from their power saving
    template <class F> double time_of(F && f, int runs) {
        double best = 1e300;
        for (int i = 0; i < runs; ++i) {
            const double t0 = now_us();
            f();
            best = std::min(best, now_us() - t0);
        }
        return best;
    }

    std::string bus(int d) const {
        char b[32] = {};
        CK(cudaDeviceGetPCIBusId(b, sizeof b, d));
        return b;
    }

    uint64_t route_key(int a, int b, int via, bool relayed) const {
        const auto place = [&](int d) {
            return d == RAM ? std::string("RAM") : bus(d);
        };
        return Board::key(place(a) + ">" + place(b) + "/" + bus(via) + (relayed ? "r" : "d"));
    }

    // a speed is measured, or taken from the board if other pools may be at work
    template <class F> void speed_of(uint64_t key, bool known, double & speed, double & latency, F && f) {
        if (known && board && board->speed(key, speed, latency)) {
            return;
        }
        const size_t N = 16 * 1024 * 1024;
        latency = f(4096);
        speed = N / std::max(1.0, f(N) - latency);
        if (board) {
            board->set_speed(key, speed, latency);
        }
    }

    void measure() {
        const bool known = board && board->company();
        const size_t N = 16 * 1024 * 1024;
        char * host;
        CK(cudaMallocHost((void **)&host, N));
        memset(host, 0, N);
        std::vector<char *> mem(n_all, nullptr);
        for (int d : devs) {
            CK(cudaSetDevice(d));
            CK(cudaMalloc((void **)&mem[d], N));
        }
        for (int a : devs) {
            for (int b : devs) {
                if (a == b) {
                    continue;
                }
                int can = 0;
                CK(cudaDeviceCanAccessPeer(&can, a, b));
                if (!can) {
                    continue;
                }
                CK(cudaSetDevice(a));
                const cudaError_t e = quiet(cudaDeviceEnablePeerAccess(b, 0));
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                    continue;
                }
                peers[a * n_all + b].ok = true;
            }
        }
        for (int a : devs) {
            for (int b : devs) {
                auto & p = peers[a * n_all + b];
                if (a == b || !p.ok) {
                    continue;
                }
                cudaStream_t s = peer[a * n_all + b];
                CK(cudaSetDevice(a));
                const auto f = [&](size_t n) {
                    return time_of(
                        [&] {
                            CK(cudaMemcpyPeerAsync(mem[b], b, mem[a], a, n, s));
                            CK(cudaStreamSynchronize(s));
                        },
                        5);
                };
                speed_of(route_key(a, b, a, false), known, p.speed, p.latency, f);
            }
        }
        for (int dir = 0; dir < 2; ++dir) {
            for (int d : devs) {
                const auto fit = [&](Route r) {
                    const auto f = [&](size_t n) {
                        return time_of(
                            [&] {
                                EventPtr e =
                                    issue(dir, d, r, dir ? host : mem[d], dir ? mem[d] : host, n, nullptr, false);
                                CK(cudaEventSynchronize(e->e));
                            },
                            5);
                    };
                    speed_of(dir ? route_key(d, RAM, r.via, r.relayed) : route_key(RAM, d, r.via, r.relayed), known,
                             r.speed, r.latency, f);
                    return r;
                };
                route[dir][d].push_back(fit({d, false, 1e4, 0}));
                for (int v : devs) {
                    if (v == d || !opt.relay || !peers[v * n_all + d].ok) {
                        continue;
                    }
                    // only through memory of the relaying device: a memcpy straight to the other device takes the link
                    // of that device, whichever stream it is on
                    if (alloc_ring(dir, v)) {
                        route[dir][d].push_back(fit({v, true, 1e4, 0}));
                    }
                }
            }
        }
        for (int d : devs) {
            CK(cudaSetDevice(d));
            CK(cudaFree(mem[d]));
        }
        CK(cudaFreeHost(host));
    }

    bool alloc_ring(int dir, int v) {
        Ring & g = rings[dir][v];
        if (g.mem) {
            return true;
        }
        CK(cudaSetDevice(v));
        g.n = opt.ring / g.slot;
        if (g.n < 2 || quiet(cudaMalloc((void **)&g.mem, g.n * g.slot)) != cudaSuccess) {
            g.mem = nullptr;
            return false;
        }
        g.busy.assign(g.n, nullptr);
        for (size_t i = 0; i < links[dir][v].streams.size(); ++i) {
            g.out.push_back(new_stream(v));
        }
        return true;
    }

    void free_ring(int dir, int v) {
        Ring & g = rings[dir][v];
        if (!g.mem) {
            return;
        }
        cudaSetDevice(v);
        for (cudaStream_t s : g.out) {
            cudaStreamSynchronize(s);
            cudaStreamDestroy(s);
        }
        cudaFree(g.mem);
        g = Ring();
    }
};

Pool::Pool(const std::vector<int> & devices, const Options & options) : impl(new Impl) {
    Impl & p = *impl;
    p.opt = options;
    p.devs = devices;
    DeviceScope scope;
    int n = 0;
    CK(cudaGetDeviceCount(&n));
    p.n_all = n;
    if (devices.empty()) {
        throw std::runtime_error("bunsui: no devices");
    }
    for (int d : devices) {
        if (d < 0 || d >= n || std::count(devices.begin(), devices.end(), d) != 1) {
            throw std::runtime_error("bunsui: bad device list");
        }
    }
    p.opt.piece = std::max<size_t>(p.opt.piece / 4096 * 4096, 64 * 1024);
    p.events->free.resize(n);
    p.peers.resize(n * n);
    p.peer.assign(n * n, nullptr);
    for (int dir = 0; dir < 2; ++dir) {
        p.links[dir].resize(n);
        p.rings[dir].resize(n);
        p.route[dir].resize(n);
        for (int d : devices) {
            for (int i = 0; i < 4; ++i) {
                p.links[dir][d].streams.push_back(p.new_stream(d));
            }
        }
    }
    for (int a : devices) {
        for (int b : devices) {
            p.peer[a * n + b] = p.new_stream(a);
        }
    }
    const char * env = getenv("BUNSUI_SHARE");
    if (options.share && !(env && std::string(env) == "0")) {
        p.board.reset(new Board());
        if (!p.board->open()) {
            p.board.reset();
            if (options.log) {
                fprintf(stderr, "bunsui: no shared memory, the copies of other processes are not seen\n");
            }
        }
    }
    for (int dir = 0; dir < 2; ++dir) {
        for (int d : devices) {
            p.links[dir][d].key = Board::key(p.bus(d));
        }
    }
    if (p.board) {
        // one after the other: two pools that measure at once would measure half the speed
        struct Lock {
            Board & b;

            explicit Lock(Board & x) : b(x) { b.lock(); }

            ~Lock() { b.unlock(); }
        } lock(*p.board);

        p.measure();
    } else {
        p.measure();
    }
    p.worker = std::thread([this] { impl->work(); });
    if (options.log) {
        for (const RouteInfo & r : routes()) {
            fprintf(stderr, "bunsui: %2d -> %2d via %d%s: %.1f GB/s, %.0f us\n", r.src, r.dst, r.via,
                    r.relayed ? " (relayed)" : "", r.gb_per_s, r.latency_us);
        }
    }
}

Pool::~Pool() {
    Impl & p = *impl;
    DeviceScope scope;
    {
        std::lock_guard<std::mutex> l(p.m);
        try {
            for (auto & t : p.background) {
                p.issue_rest(*t);
            }
        } catch (...) {
        }
        p.background.clear();
        p.stop = true;
    }
    p.cv.notify_all();
    p.worker.join();
    for (int dir = 0; dir < 2; ++dir) {
        for (int d : p.devs) {
            for (cudaStream_t s : p.links[dir][d].streams) {
                cudaStreamSynchronize(s);
                cudaStreamDestroy(s);
            }
            p.free_ring(dir, d);
        }
    }
    for (cudaStream_t s : p.peer) {
        if (s) {
            cudaStreamSynchronize(s);
            cudaStreamDestroy(s);
        }
    }
}

Ticket Pool::submit(const Request & r) {
    Impl & p = *impl;
    for (int x : {r.src_place, r.dst_place}) {
        if (x != RAM && !p.has(x)) {
            throw std::runtime_error("bunsui: unknown place");
        }
    }
    if (r.src_place == RAM && r.dst_place == RAM) {
        throw std::runtime_error("bunsui: a copy within the RAM is not for the links");
    }
    DeviceScope scope;
    auto t = std::make_shared<TicketState>();
    t->req = r;
    std::lock_guard<std::mutex> l(p.m);
    if (!p.failed.empty()) {
        throw std::runtime_error(p.failed);
    }
    if (r.has_after) {
        CK(cudaSetDevice(r.after_device));
        t->after = p.record(r.after_device, r.after);
    }
    if (r.priority == Priority::Demand) {
        p.issue_rest(*t);
    } else {
        p.background.push_back(t);
        p.cv.notify_one();
    }
    return t;
}

void Pool::wait_on(cudaStream_t stream, int device, const Ticket & t) {
    DeviceScope scope;
    std::lock_guard<std::mutex> l(impl->m);
    impl->need(t);
    CK(cudaSetDevice(device));
    for (const auto & e : t->ends) {
        CK(cudaStreamWaitEvent(stream, e->e, 0));
    }
}

void Pool::wait(const Ticket & t) {
    DeviceScope scope;
    std::vector<EventPtr> ends;
    {
        std::lock_guard<std::mutex> l(impl->m);
        impl->need(t);
        ends = t->ends;
    }
    for (const auto & e : ends) {
        CK(cudaEventSynchronize(e->e));
    }
}

bool Pool::done(const Ticket & t) {
    std::lock_guard<std::mutex> l(impl->m);
    if (!impl->failed.empty()) {
        throw std::runtime_error(impl->failed);
    }
    if (t->issued < t->req.size) {
        return false;
    }
    for (const auto & e : t->ends) {
        const cudaError_t q = quiet(cudaEventQuery(e->e));
        if (q == cudaErrorNotReady) {
            return false;
        }
        CK(q);
    }
    return true;
}

std::vector<Part> Pool::plan(int src, int dst, size_t size) const {
    const Impl & p = *impl;
    if ((src == RAM) == (dst == RAM)) {
        return {{src == RAM ? dst : src, 0, size}};
    }
    const int dir = dst == RAM, dev = dir ? src : dst;
    if (!p.has(dev)) {
        throw std::runtime_error("bunsui: unknown place");
    }
    std::vector<RouteState> st;
    for (const Route & r : p.route[dir][dev]) {
        st.push_back({r.speed, r.latency, 0});
    }
    const auto part = split(size, st);
    std::vector<Part> res;
    size_t at = 0;
    for (size_t i = 0; i < part.size(); ++i) {
        if (part[i]) {
            res.push_back({p.route[dir][dev][i].via, at, part[i]});
            at += part[i];
        }
    }
    return res;
}

std::vector<RouteInfo> Pool::routes() const {
    std::vector<RouteInfo> v;
    const Impl & p = *impl;
    for (int dir = 0; dir < 2; ++dir) {
        for (int d : p.devs) {
            for (const Route & r : p.route[dir][d]) {
                v.push_back({dir ? d : RAM, dir ? RAM : d, r.via, r.relayed, r.speed / 1e3, r.latency});
            }
        }
    }
    for (int a : p.devs) {
        for (int b : p.devs) {
            const auto & x = p.peers[a * p.n_all + b];
            if (a != b && x.ok) {
                v.push_back({a, b, a, false, x.speed / 1e3, x.latency});
            }
        }
    }
    return v;
}

} // namespace bunsui

using namespace bunsui;
static thread_local std::string last_error;

template <class R, class F> static R guard(R bad, F && f) {
    try {
        return f();
    } catch (const std::exception & e) {
        last_error = e.what();
        return bad;
    }
}

#define POOL(p) (*(Pool *)(p))
#define TICKET(t) (*(Ticket *)(t))
extern "C" {
const char * bunsui_error(void) {
    return last_error.c_str();
}

void * bunsui_create(const int * d, int n, int relay) {
    return guard((void *)nullptr, [&] {
        Options o;
        o.relay = relay != 0;
        return (void *)new Pool(std::vector<int>(d, d + n), o);
    });
}

void bunsui_destroy(void * p) {
    delete (Pool *)p;
}

void * bunsui_submit(void * p, void * dst, int dp, const void * src, int sp, size_t size, int bg, void * after,
                     int ad) {
    return guard((void *)nullptr, [&] {
        Request r{dst, dp, src, sp, size};
        r.priority = bg ? Priority::Background : Priority::Demand;
        r.has_after = ad >= 0;
        r.after = (cudaStream_t)after;
        r.after_device = ad;
        return (void *)new Ticket(POOL(p).submit(r));
    });
}

int bunsui_wait_on(void * p, void * s, int d, void * t) {
    return guard(-1, [&] {
        POOL(p).wait_on((cudaStream_t)s, d, TICKET(t));
        return 0;
    });
}

int bunsui_wait(void * p, void * t) {
    return guard(-1, [&] {
        POOL(p).wait(TICKET(t));
        return 0;
    });
}

int bunsui_done(void * p, void * t) {
    return guard(-1, [&] { return (int)POOL(p).done(TICKET(t)); });
}

void bunsui_release(void * t) {
    delete (Ticket *)t;
}

int bunsui_plan(void * p, int s, int d, size_t size, int max, int * via, size_t * offs, size_t * part) {
    return guard(-1, [&] {
        const auto v = POOL(p).plan(s, d, size);
        if ((int)v.size() > max) {
            throw std::runtime_error("bunsui: more parts than room");
        }
        for (size_t i = 0; i < v.size(); ++i) {
            via[i] = v[i].via;
            offs[i] = v[i].offset;
            part[i] = v[i].size;
        }
        return (int)v.size();
    });
}

int bunsui_describe(void * p, char * text, size_t max) {
    return guard(-1, [&] {
        std::string s;
        char b[160];
        for (const auto & r : POOL(p).routes()) {
            snprintf(b, sizeof b, "%d -> %d via %d%s: %.1f GB/s, %.0f us\n", r.src, r.dst, r.via,
                     r.relayed ? " (relayed)" : "", r.gb_per_s, r.latency_us);
            s += b;
        }
        snprintf(text, max, "%s", s.c_str());
        return 0;
    });
}
}
