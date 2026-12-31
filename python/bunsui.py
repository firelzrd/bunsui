"""bunsui from Python: copies between RAM and GPUs over all links. Addresses are ints (tensor.data_ptr()), streams are cudaStream_t ints (torch: stream.cuda_stream)."""
import ctypes as C, os
RAM = -1

class Pool:
    def __init__(self, devices, relay=True, lib=None):
        L = self._l = C.CDLL(lib or os.environ.get("BUNSUI_LIB", "libbunsui.so")); P, I, Z = C.c_void_p, C.c_int, C.c_size_t
        for name, res, args in (("error", C.c_char_p, []), ("create", P, [C.POINTER(I), I, I]), ("destroy", None, [P]), ("submit", P, [P, P, I, P, I, Z, I, P, I]), ("wait_on", I, [P, P, I, P]),
                                ("wait", I, [P, P]), ("done", I, [P, P]), ("release", None, [P]), ("plan", I, [P, I, I, Z, I, C.POINTER(I), C.POINTER(Z), C.POINTER(Z)]), ("describe", I, [P, C.c_char_p, Z])):
            f = getattr(L, "bunsui_" + name); f.restype = res; f.argtypes = args
        self._p = self._ok(L.bunsui_create((I * len(devices))(*devices), len(devices), int(relay)))
    def _ok(self, r):
        if r is None or r == -1: raise RuntimeError(self._l.bunsui_error().decode())
        return r
    def submit(self, dst, dst_place, src, src_place, size, background=False, after=None, after_device=0):
        """after: a stream whose present work comes first. Keep the memory alive until the copy is done."""
        return Ticket(self, self._ok(self._l.bunsui_submit(self._p, dst, dst_place, src, src_place, size, int(background), after, -1 if after is None else after_device)))
    def plan(self, src_place, dst_place, size):
        v, o, s = (C.c_int * 16)(), (C.c_size_t * 16)(), (C.c_size_t * 16)()
        n = self._ok(self._l.bunsui_plan(self._p, src_place, dst_place, size, 16, v, o, s)); return [(v[i], o[i], s[i]) for i in range(n)]
    def describe(self):
        b = C.create_string_buffer(8192); self._ok(self._l.bunsui_describe(self._p, b, 8192)); return b.value.decode()
    def close(self):
        if self._p: self._l.bunsui_destroy(self._p); self._p = None

class Ticket:
    def __init__(self, pool, t): self._pool, self._t = pool, t
    def wait_on(self, stream, device): self._pool._ok(self._pool._l.bunsui_wait_on(self._pool._p, stream, device, self._t))
    def wait(self): self._pool._ok(self._pool._l.bunsui_wait(self._pool._p, self._t))
    def done(self): return self._pool._ok(self._pool._l.bunsui_done(self._pool._p, self._t)) == 1
    def __del__(self):
        if self._t: self._pool._l.bunsui_release(self._t); self._t = None
