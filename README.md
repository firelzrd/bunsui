# bunsui

*Bunsui* (分水) is Japanese for dividing a stream of water among channels.

bunsui copies data between host memory and NVIDIA GPUs over **all the links at once**. Name the source and the destination: the library finds the routes, divides the data, and all parts arrive together.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/routes-dark.svg">
  <img src="docs/routes-light.svg" width="100%" alt="20% of the data takes the x4 link of GPU 1, 80% the x16 link of GPU 0 and then NVLink">
</picture>

A GPU in a slow PCIe slot no longer waits for its own link: the fast link of its neighbour works for it, too.

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/time-dark.svg">
  <img src="docs/time-light.svg" width="100%" alt="One block of 3.5 MB: 1265 microseconds over the own link, 274 with bunsui">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/speed-dark.svg">
  <img src="docs/speed-light.svg" width="100%" alt="Throughput with the own link only and with bunsui, numbers in the table below">
</picture>

<details>
<summary>Numbers and conditions</summary>

Two RTX 3090, PCIe 3.0 x16 and x4, NVLink. Blocks of 3.5 MB from pinned memory, medians of 40 runs (`tests/gpu.cpp`). This is the only machine it has been measured on so far.

| Copy | Own link only | bunsui | |
|---|---:|---:|---:|
| RAM to GPU 1 (x4), 1 block | 1265 us | 274 us | 4.6x |
| GPU 1 to RAM, 4 blocks | 4500 us | 1237 us | 3.6x |
| 4 blocks to each GPU at the same time | 4974 us | 2050 us | 2.4x |
| RAM to GPU 0 (x16), 1 block | 315 us | 270 us | 1.17x |
| 8 blocks to GPU 0 and 2 to GPU 1 | 2508 us | 2545 us | 0.99x |

</details>

The GPUs must be able to access each other's memory (`cudaDeviceCanAccessPeer`). Otherwise every copy takes the direct route.

## Use

```cpp
#include "bunsui.h"

bunsui::Pool pool({0, 1});                 // measures the links, a fraction of a second

bunsui::Request r;
r.dst = dst; r.dst_place = 1;              // GPU 1
r.src = src; r.src_place = bunsui::RAM;
r.size = size;

bunsui::Ticket t = pool.submit(r);         // needed now: issued at once
pool.wait_on(stream, 1, t);                // the stream of GPU 1 waits, the caller does not
```

**Background copies** go in small pieces while the links are idle, so that urgent copies pass them. As soon as somebody waits for one, the rest of it is issued at once:

```cpp
r.priority = bunsui::Priority::Background;
bunsui::Ticket b = pool.submit(r);
```

**Order.** A copy can start after the work that is on a stream now:

```cpp
r.has_after = true;
r.after = stream;
r.after_device = 1;
```

**Only the plan.** If you issue the copies yourself, for example from kernels in a CUDA graph, take the division alone:

```cpp
for (const bunsui::Part & p : pool.plan(bunsui::RAM, 1, size)) {
    // p.via: the device whose link to the host to use, p.offset, p.size
}
```

There is a C interface at the end of `include/bunsui.h`, and a Python one over it in `python/bunsui.py`. It takes addresses and stream handles as integers, e.g. `tensor.data_ptr()` and `stream.cuda_stream` of PyTorch.

## Rules

- Pin the host memory. Other host memory works too, but only over the direct route.
- Keep source and destination alive and unchanged until the copy is done.
- Do not submit inside a CUDA graph capture. Use `plan` there.
- Several processes may each have a pool. Pools of the same user see each other's copies through `/dev/shm`: a link that another process uses gets a smaller part. With two processes that copy to the GPUs at the same time, this brought up to 13% on our machine, and nothing when both copy to the GPU with the slow link. It does not give one process priority over another: an urgent copy next to background copies of another process was at most 10% faster, in one of two runs not at all. Containers must share `/dev/shm` for that (`--ipc=host`). `Options::share = false` or `BUNSUI_SHARE=0` turns it off.
- Copies that do not go through a pool are not seen, also those that you issue yourself after `plan`.
- Each GPU that relays keeps 16 MB of staging memory per direction (`Options::ring`).

## Build

Linux, C++17, CUDA toolkit.

```sh
cmake -B build
cmake --build build
ctest --test-dir build --output-on-failure   # "split" and "board" need no GPU, the others do
```

Or compile the two files in `src` into your project, with `include` on the path.

## How it works

- At the start the pool measures the speed and the latency of every route.
- For each copy it solves for the time at which all routes would end together, given what is already on the links. Routes that would not help get nothing, so small copies stay on the direct link.
- Each pool writes into shared memory until when its copies keep each link busy. Copies of different processes run side by side on a link, so the pool counts with a share of its speed until the others are done. The entries are points in time: those of a killed process are over by themselves.
- A relayed part goes through a ring of buffers on the relaying GPU, so that its two steps overlap. This detour is needed: a plain `cudaMemcpyAsync` from the host to another GPU takes the link of the *destination*, whichever stream it is on. (A kernel on the relaying GPU that reads host memory and writes to the other GPU works as well.)

## License

MIT, see [LICENSE](LICENSE).
