#include "bunsui_board.h"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <fcntl.h>
#include <random>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace bunsui {

constexpr int64_t longest = 10000000; // us. A later end is no estimate

Board::Board(const std::string & name) {
    // the number is that of the layout
    const std::string path = "/dev/shm/" + (name.empty() ? "bunsui-1-" + std::to_string(getuid()) : name);
    fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
    struct stat st;
    // zeros are an empty board, so it does not matter who creates it
    if (fd < 0 || fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != getuid() ||
        (st.st_size < (off_t)sizeof(Mem) && ftruncate(fd, sizeof(Mem)) != 0)) {
        if (fd >= 0) {
            close(fd);
        }
        fd = -1;
        return;
    }
    void * p = mmap(nullptr, sizeof(Mem), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        close(fd);
        fd = -1;
        return;
    }
    mem = (Mem *)p;
    space = stat("/proc/self/ns/pid", &st) == 0 ? (uint64_t)st.st_ino : 0;
    std::random_device rd;
    token = ((uint64_t)rd() << 32 | rd()) | 1;
    take_slot();
}

Board::~Board() {
    if (!mem) {
        return;
    }
    if (own && own->owner == token) {
        for (auto & l : own->link) {
            l = 0;
        }
        uint64_t t = token;
        own->owner.compare_exchange_strong(t, 0);
    }
    munmap(mem, sizeof(Mem));
    close(fd);
}

bool Board::gone(const Slot & s) const {
    return s.space == space && s.pid > 0 && kill((pid_t)s.pid, 0) != 0 && errno == ESRCH;
}

void Board::take_slot() {
    own = nullptr;
    for (Slot & s : mem->slots) {
        uint64_t o = s.owner;
        // the pid of a slot that is being taken may still be the old one: then two pools share it until one finds out
        if ((o == 0 || gone(s)) && s.owner.compare_exchange_strong(o, token)) {
            s.pid = getpid();
            s.space = space;
            for (int i = 0; i < n_links; ++i) {
                s.link[i] = 0;
                for (auto & d : s.until[i]) {
                    d[0] = d[1] = 0;
                }
            }
            own = &s;
            return;
        }
    }
}

void Board::busy(uint64_t link, int dir, bool background, double until) {
    if (!mem) {
        return;
    }
    if (!own || own->owner != token) {
        take_slot();
    }
    if (!own) {
        return;
    }
    for (int i = 0; i < n_links; ++i) {
        if (own->link[i] == 0) {
            own->link[i] = link;
        }
        if (own->link[i] == link) {
            own->until[i][dir][background] = (int64_t)until;
            return;
        }
    }
}

Load Board::others(uint64_t link, int dir, bool background, double now) const {
    Load res;
    if (!mem) {
        return res;
    }
    for (const Slot & s : mem->slots) {
        if (&s == own || s.owner == 0) {
            continue;
        }
        for (int i = 0; i < n_links && s.link[i] != 0; ++i) {
            if (s.link[i] == link) {
                const double left = (double)s.until[i][dir][background] - now;
                if (left > 0 && left < longest) {
                    res.us += left;
                    res.n++;
                }
                break;
            }
        }
    }
    return res;
}

void Board::lock() {
    if (mem) {
        while (flock(fd, LOCK_EX) != 0 && errno == EINTR) {
        }
    }
}

void Board::unlock() {
    if (mem) {
        flock(fd, LOCK_UN);
    }
}

bool Board::company() const {
    if (mem) {
        for (const Slot & s : mem->slots) {
            if (&s != own && s.owner != 0 && s.space == space && !gone(s)) {
                return true;
            }
        }
    }
    return false;
}

bool Board::speed(uint64_t route, double & speed, double & latency) const {
    if (mem) {
        for (const RouteSpeed & r : mem->routes) {
            if (r.key == route) {
                speed = r.speed / 1e3;
                latency = r.latency / 1e3;
                return true;
            }
        }
    }
    return false;
}

void Board::set_speed(uint64_t route, double speed, double latency) {
    if (mem) {
        for (RouteSpeed & r : mem->routes) {
            if (r.key == route || r.key == 0) {
                r.speed = (int64_t)(speed * 1e3);
                r.latency = (int64_t)(latency * 1e3);
                r.key = route;
                return;
            }
        }
    }
}

uint64_t Board::key(const std::string & text) {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : text) {
        h = (h ^ c) * 1099511628211ull;
    }
    return h ? h : 1;
}

} // namespace bunsui
