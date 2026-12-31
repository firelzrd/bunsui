// what processes tell each other, without a GPU
#include "bunsui_board.h"
#include <chrono>
#include <cstdio>
#include <memory>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
using namespace bunsui;
static int bad = 0;

static void ck(bool ok, const char * s) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", s);
    fflush(stdout);
    bad += !ok;
}

static double now() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    const std::string name = "bunsui-test-" + std::to_string(getpid());
    const uint64_t A = Board::key("A"), B = Board::key("B");
    int up[2], down[2];
    if (pipe(up) || pipe(down)) {
        return 1;
    }
    char c = 0;
    const pid_t child = fork();
    if (child == 0) {
        Board b(name);
        b.busy(A, 0, false, now() + 5e6);
        b.busy(B, 1, true, now() + 5e6);
        b.lock();
        b.set_speed(7, 12000, 5.5);
        b.unlock();
        if (write(up[1], "x", 1) != 1 || read(down[0], &c, 1) != 1) {
            _exit(1);
        }
        b.busy(A, 0, false, 0);
        if (write(up[1], "x", 1) != 1) {
            _exit(1);
        }
        pause(); // killed here, its slot stays
    }
    Board b(name);
    ck(b.open(), "open");
    ck(read(up[0], &c, 1) == 1, "the other process is up");
    Load l = b.others(A, 0, false, now());
    ck(l.n == 1 && l.us > 3e6 && l.us <= 5e6, "its copies are seen");
    ck(b.others(A, 1, false, now()).n == 0 && b.others(A, 0, true, now()).n == 0 &&
           b.others(B, 1, true, now()).n == 1 && b.others(B, 1, false, now()).n == 0,
       "by link, direction and priority");
    double s = 0, t = 0;
    ck(b.company() && b.speed(7, s, t) && s == 12000 && t == 5.5 && !b.speed(8, s, t), "its measurements as well");
    b.busy(A, 0, false, now() + 1e6);
    ck(b.others(A, 0, false, now()).n == 1, "the own copies are not counted");
    ck(write(down[1], "x", 1) == 1 && read(up[0], &c, 1) == 1 && b.others(A, 0, false, now()).n == 0,
       "an idle link is free at once");
    ck(b.others(B, 1, true, now() + 6e6).n == 0, "old entries are over without any cleaning");
    kill(child, SIGKILL);
    waitpid(child, nullptr, 0);
    ck(!b.company(), "a killed process is no company");
    {
        // all slots can be taken again, also the one of the killed process
        std::vector<std::unique_ptr<Board>> v;
        for (int i = 0; i < 63; ++i) {
            v.emplace_back(new Board(name));
            v.back()->busy(A, 1, false, now() + 5e6);
        }
        ck(b.others(A, 1, false, now()).n == 63, "64 pools");
        Board more(name);
        more.busy(A, 1, false, now() + 5e6);
        ck(b.others(A, 1, false, now()).n == 63, "one more is not seen, but does no harm");
    }
    ck(b.others(A, 1, false, now()).n == 0 && !b.company(), "closed pools leave");
    unlink(("/dev/shm/" + name).c_str());
    printf(bad ? "%d failed\n" : "board: all passed\n", bad);
    return bad != 0;
}
