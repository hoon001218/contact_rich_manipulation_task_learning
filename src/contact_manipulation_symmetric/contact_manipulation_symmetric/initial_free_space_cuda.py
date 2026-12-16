"""On-device counterpart of initial_free_space for the calibrated shelf sensor.

Only first-hit depth, pinhole calibration, camera pose and the visible Blocker
fit enter this path. Projection and threshold tests retain double precision.
No grid, depth image or variable-length component list is read back by Python.
"""
from functools import lru_cache

import torch
import warp as wp

from .initial_free_space import ShelfGrid

wp.set_module_options({"fuse_fp": False})


@wp.func
def _axes(p: wp.array2d(dtype=wp.float32), n: int):
    # _camera_axes, with camera right/down/forward as columns.
    w = wp.float64(p[n, 7])
    x = wp.float64(p[n, 8])
    y = wp.float64(p[n, 9])
    z = wp.float64(p[n, 10])
    one = wp.float64(1.0)
    two = wp.float64(2.0)
    return wp.mat33d(one - two*(y*y + z*z), two*(x*y - w*z), two*(x*z + w*y),
                     two*(x*y + w*z), one - two*(x*x + z*z), two*(y*z - w*x),
                     two*(x*z - w*y), two*(y*z + w*x), one - two*(x*x + y*y))


@wp.kernel(enable_backward=False)
def _rays(p: wp.array2d(dtype=wp.float32), width: int, x0: wp.float64, y0: wp.float64,
          top: wp.float64, pitch: wp.float64, limit: wp.array2d(dtype=wp.float64),
          surface: wp.array3d(dtype=wp.int32)):
    n, i = wp.tid()
    d = wp.float64(p[n, 20 + i])
    limit[n, i] = wp.float64(0.0)
    if not (d > wp.float64(0.0) and d <= wp.float64(2.5)):
        return
    # Preserve half-pixel centers and unnormalized camera-Z depth.
    u = (wp.float64(i % width) + wp.float64(0.5) - wp.float64(p[n, 13])) / wp.float64(p[n, 11])
    v = (wp.float64(i // width) + wp.float64(0.5) - wp.float64(p[n, 16])) / wp.float64(p[n, 15])
    ray = _axes(p, n) * wp.vec3d(u, v, wp.float64(1.0))
    if ray[2] < wp.float64(0.0):
        plane = (top - wp.float64(p[n, 6])) / ray[2]
        if d > plane:
            limit[n, i] = plane
            return
    limit[n, i] = d
    if d < wp.float64(2.5):
        x = int(wp.floor((wp.float64(p[n, 4]) + d * ray[0] - x0) / pitch))
        y = int(wp.floor((wp.float64(p[n, 5]) + d * ray[1] - y0) / pitch))
        if x >= 0 and x < surface.shape[1] and y >= 0 and y < surface.shape[2]:
            wp.atomic_max(surface, n, x, y, 1)


@wp.kernel(enable_backward=False)
def _probe(p: wp.array2d(dtype=wp.float32), width: int, x0: wp.float64, y0: wp.float64,
           top: wp.float64, pitch: wp.float64, limit: wp.array2d(dtype=wp.float64),
           surface: wp.array3d(dtype=wp.int32), margin: wp.array3d(dtype=wp.float64)):
    n, i, j = wp.tid()
    margin[n, i, j] = wp.float64(0.0)
    if surface[n, i, j] != 0:
        return
    x = x0 + (wp.float64(i) + wp.float64(0.5)) * pitch - wp.float64(p[n, 4])
    y = y0 + (wp.float64(j) + wp.float64(0.5)) * pitch - wp.float64(p[n, 5])
    focal = wp.float64(p[n, 11])
    pose = wp.transpose(_axes(p, n))
    projection = wp.mat33d(focal, wp.float64(0.0), wp.float64(p[n, 13]),
                            wp.float64(0.0), wp.float64(p[n, 15]), wp.float64(p[n, 16]),
                            wp.float64(0.0), wp.float64(0.0), wp.float64(1.0)) * pose
    radius = wp.float64(0.0)
    for h in range(4):
        z = top + wp.float64(25 + h * 15) / wp.float64(1000.0) - wp.float64(p[n, 6])
        point = projection * wp.vec3d(x, y, z)
        d = point[2]
        if d <= wp.float64(0.0):
            return
        u = int(wp.floor(point[0] / d - wp.float64(0.5)))
        v = int(wp.floor(point[1] / d - wp.float64(0.5)))
        if u < 0 or v < 0 or u + 1 >= width or v + 1 >= limit.shape[1] // width:
            return
        k = v * width + u
        stop = wp.min(wp.min(limit[n, k], limit[n, k + width]),
                      wp.min(limit[n, k + 1], limit[n, k + width + 1]))
        if d + wp.float64(1.0) / wp.float64(200.0) >= stop:
            return
        radius = wp.max(radius, d / focal)
    margin[n, i, j] = radius


@wp.kernel(enable_backward=False)
def _clearance(margin: wp.array3d(dtype=wp.float64), pitch: wp.float64, free: wp.array3d(dtype=wp.uint8)):
    # Only the EDT threshold is required. Search the local disk of one projected
    # pixel instead of constructing the full distance transform for each view.
    n, i, j = wp.tid()
    free[n, i, j] = wp.uint8(0)
    radius = margin[n, i, j]
    if radius == wp.float64(0.0):
        return
    r = int(wp.ceil(radius / pitch))
    for a in range(wp.max(0, i - r), wp.min(margin.shape[1], i + r + 1)):
        for b in range(wp.max(0, j - r), wp.min(margin.shape[2], j + r + 1)):
            if margin[n, a, b] == wp.float64(0.0):
                dx = wp.float64(a - i) * pitch
                dy = wp.float64(b - j) * pitch
                if wp.sqrt(dx * dx + dy * dy) <= radius:
                    return
    free[n, i, j] = wp.uint8(1)


# One CUDA block owns one shelf. Every rectangle lies in a single connected
# component, so cutting the global winner only changes that component. This
# interleaves the same independent cuts as _partition without CPU labeling.
# A wide, thin strip can outscore a square by area. Stop on the maximum AREA
# remaining, never simply after six cuts or on the area of the short-side winner.
@wp.func_native(r"""
    const int t = threadIdx.x;
    const float* fit = packed.data + scene * stride;
    if (!(isfinite(fit[0]) && isfinite(fit[1]) && isfinite(fit[2]) && isfinite(fit[3])
          && fit[2] > 0 && fit[3] > 0)) return;
    const double bx = (fit[0] - x0) / pitch, by = (fit[1] - y0) / pitch;
    const int cells = nx * ny;
    __shared__ unsigned char heights[128 * 256];
    __shared__ unsigned long long winner;
    __shared__ int max_area, back, left, depth, width, used;
    __shared__ double threshold;
    struct Tile { int area, x, y, end_x, end_y; double distance; };
    __shared__ Tile top_tiles[16];
    for (int k = t; k < cells; k += blockDim.x)
        heights[k] = mask.data[scene * cells + k];
    if (t == 0) {
        threshold = static_cast<double>(fit[2]) * static_cast<double>(fit[3]);
        used = 0;
    }
    __syncthreads();
    while (true) {
        if (t == 0) { winner = 0; max_area = 0; }
        if (t < ny) {
            int h = 0;
            for (int k = t; k < cells; k += ny) {
                h = heights[k] ? h + 1 : 0;
                heights[k] = h;
            }
        }
        __syncthreads();
        unsigned long long best = 0;
        int largest = 0;
        for (int k = t; k < cells; k += blockDim.x) {
            int h = heights[k], col = k % ny;
            if (!h || (col && heights[k - 1] == h)) continue;
            int lo = col, hi = col + 1, start = k - col;
            while (lo > 0 && heights[start + lo - 1] >= h) --lo;
            while (hi < ny && heights[start + hi] >= h) ++hi;
            int w = hi - lo, area = w * h;
            // Same priority as _largest_rectangle: short side, area, front,
            // depth, then the leftmost plateau. 16 bits suffice for area.
            unsigned long long key = (unsigned long long)(w < h ? w : h);
            key = (key << 16) | area;
            key = (key << 8) | (k / ny + 1);
            key = (key << 8) | h;
            key = (key << 8) | (255 - lo);
            if (key > best) best = key;
            if (area > largest) largest = area;
        }
        if (largest) {
            atomicMax(&winner, best);
            atomicMax(&max_area, largest);
        }
        __syncthreads();
        if (t == 0) {
            depth = 0;
            if (winner && max_area * (pitch * pitch) >= threshold) {
                left = 255 - static_cast<int>(winner & 255);
                depth = static_cast<int>((winner >> 8) & 255);
                back = static_cast<int>((winner >> 16) & 255) - depth;
                int area = static_cast<int>((winner >> 24) & 65535);
                width = area / depth;
                if (area * (pitch * pitch) >= threshold) {
                    double dx = fmax(0., fmax(back - bx, bx - (back + depth)));
                    double dy = fmax(0., fmax(left - by, by - (left + width)));
                    Tile v = {area, back, left, back + depth, left + width, sqrt(dx * dx + dy * dy)};
                    // Disjoint tiles have distinct (back,left) origins.
                    int at = 0;
                    while (at < used) {
                        Tile a = top_tiles[at];
                        if (area > a.area || (area == a.area && (v.distance < a.distance ||
                            (v.distance == a.distance && (back < a.x || (back == a.x && left < a.y)))))) break;
                        ++at;
                    }
                    if (at < capacity) {
                        if (used < capacity) ++used;
                        for (int j = used - 1; j > at; --j) top_tiles[j] = top_tiles[j-1];
                        top_tiles[at] = v;
                        if (used == capacity) threshold = top_tiles[used - 1].area * (pitch * pitch);
                    }
                }
            }
        }
        __syncthreads();
        if (!depth) break;
        for (int k = t; k < width * depth; k += blockDim.x)
            heights[(back + k / width) * ny + left + k % width] = 0;
        __syncthreads();
    }
    if (t < used) {
        Tile v = top_tiles[t];
        float* out = nodes.data + (scene * capacity + t) * 9;
        out[0] = x0 + (v.x + v.end_x) * (.5 * pitch);
        out[1] = y0 + (v.y + v.end_y) * (.5 * pitch);
        out[2] = top;
        out[4] = (v.end_y - v.y) * (.5 * pitch);
        out[6] = (v.end_x - v.x) * (.5 * pitch);
    }
""")
def _cut(mask: wp.array(dtype=wp.uint8), packed: wp.array(dtype=wp.float32), nodes: wp.array(dtype=wp.float32),
         scene: int, stride: int, nx: int, ny: int, capacity: int,
         x0: wp.float64, y0: wp.float64, top: wp.float64, pitch: wp.float64):
    ...


@wp.kernel(enable_backward=False)
def _select(mask: wp.array(dtype=wp.uint8), packed: wp.array(dtype=wp.float32), nodes: wp.array(dtype=wp.float32),
            stride: int, nx: int, ny: int, capacity: int,
            x0: wp.float64, y0: wp.float64, top: wp.float64, pitch: wp.float64):
    _cut(mask, packed, nodes, wp.tid() // 256, stride, nx, ny, capacity, x0, y0, top, pitch)


@lru_cache(maxsize=8)
def _shape(grid: ShelfGrid):
    xs, ys = grid.center_axes()
    return len(xs), len(ys)


def supported(grid, capacity):
    nx, ny = _shape(grid)
    return nx <= 128 and ny <= 256 and 0 < capacity <= 16


def _launch_context(packed):
    wp.init()
    return wp.stream_from_torch(torch.cuda.current_stream(packed.device))


def free_mask_cuda(packed, grid, image_shape):
    """Return the per-view shelf masks without host synchronization."""
    height, width = image_shape
    if (not packed.is_cuda or packed.dtype != torch.float32 or packed.ndim != 2 or not len(packed)
            or min(height, width) < 2 or packed.shape[1] != 20 + height * width):
        raise ValueError("Expected CUDA float32 rows of Blocker fit, pinhole camera and depth.")
    stream = _launch_context(packed)
    n = len(packed)
    shape = (n, *_shape(grid))
    limit = torch.empty((n, height * width), device=packed.device, dtype=torch.float64)
    surface = torch.zeros(shape, device=packed.device, dtype=torch.int32)
    margin = torch.empty(shape, device=packed.device, dtype=torch.float64)
    free = torch.empty(shape, device=packed.device, dtype=torch.uint8)
    args = [wp.from_torch(packed), width, grid.x_range[0], grid.y_range[0], grid.top, grid.pitch,
            wp.from_torch(limit), wp.from_torch(surface)]
    wp.launch(_rays, dim=limit.shape, inputs=args, stream=stream)
    wp.launch(_probe, dim=shape, inputs=[*args, wp.from_torch(margin)], stream=stream)
    wp.launch(_clearance, dim=shape, inputs=[wp.from_torch(margin), grid.pitch, wp.from_torch(free)], stream=stream)
    return free.view(torch.bool)


def select_nodes_cuda(free, packed, grid, capacity):
    """Cut each shelf independently and retain the area/distance-ranked nodes."""
    if (not supported(grid, capacity) or not len(packed) or free.shape != (len(packed), *_shape(grid))
            or not packed.is_cuda or packed.dtype != torch.float32 or packed.ndim != 2 or packed.shape[1] < 4
            or free.device != packed.device or free.dtype != torch.bool):
        raise ValueError("Invalid CUDA shelf masks, Blocker fits or space capacity.")
    nodes = packed.new_zeros((len(packed), capacity, 9))
    # Native shared-memory reduction indexes the flattened buffers at unit stride.
    wp.launch(_select, dim=len(packed) * 256, block_dim=256, stream=_launch_context(packed),
              inputs=[wp.from_torch(free.contiguous().view(torch.uint8).view(-1)), wp.from_torch(packed.contiguous().view(-1)),
                      wp.from_torch(nodes.view(-1)), packed.shape[1], *_shape(grid), capacity,
                      grid.x_range[0], grid.y_range[0], grid.top, grid.pitch])
    return nodes


def space_nodes_cuda(packed, grid, capacity, image_shape):
    return select_nodes_cuda(free_mask_cuda(packed, grid, image_shape), packed, grid, capacity)
