// What the pools of all processes of a user have on the links, in shared memory. No CUDA in here.
// Each pool writes until when its copies keep a link busy. These are points in time, so nothing has to be cleaned up:
// what a killed process has written is over soon.
#pragma once
#include <atomic>
#include <cstdint>
#include <string>

namespace bunsui {

struct Load {
    double us = 0; // work of the other pools on the link, us
    int n = 0;     // number of these pools
};

class Board {
public:
    explicit Board(const std::string & name = ""); // "": the one of this user. Not open if there is no shared memory
    ~Board();
    Board(const Board &) = delete;
    Board & operator=(const Board &) = delete;

    bool open() const { return mem != nullptr; }

    // now and until: us of CLOCK_MONOTONIC (std::chrono::steady_clock), it is the same for all processes
    void busy(uint64_t link, int dir, bool background, double until);
    Load others(uint64_t link, int dir, bool background, double now) const;

    // the speeds of the routes, measured by the first pool: another one would measure them next to its copies
    void lock();
    void unlock();
    bool company() const; // there is another pool of a living process
    bool speed(uint64_t route, double & speed, double & latency) const;
    void set_speed(uint64_t route, double speed, double latency);

    static uint64_t key(const std::string & text); // never 0

private:
    static constexpr int n_slots = 64, n_links = 16, n_routes = 512;

    struct Slot {
        std::atomic<uint64_t> owner; // 0: free
        std::atomic<int64_t> pid;
        std::atomic<uint64_t> space; // the numbers of processes are those of this namespace
        std::atomic<uint64_t> link[n_links];
        std::atomic<int64_t> until[n_links][2][2]; // us, by direction and background
    };

    struct RouteSpeed {
        std::atomic<uint64_t> key;
        std::atomic<int64_t> speed, latency; // 1/1000
    };

    struct Mem {
        Slot slots[n_slots];
        RouteSpeed routes[n_routes];
    };

    static_assert(std::atomic<uint64_t>::is_always_lock_free, "atomics must work between processes");

    bool gone(const Slot & s) const;
    void take_slot();

    Mem * mem = nullptr;
    int fd = -1;
    Slot * own = nullptr;
    uint64_t token = 0, space = 0;
};

} // namespace bunsui
