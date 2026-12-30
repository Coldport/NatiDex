// Photo preparation for training: resize, flip, rotate, recolour, normalise.
// Standard library only. Called from fast_loader.py through ctypes, which releases
// Python's lock, so one process can prepare photos on every core.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {

// Triangle filter widened when shrinking: the same antialiased bilinear resize as Pillow,
// which the server and the Pi use when identifying, so the model sees matching pixels.
struct Filter {
    int taps = 0;
    std::vector<int> start, count;
    std::vector<float> weight;

    void build(int in, int out) {
        const double scale = double(in) / out, support = std::max(scale, 1.0);
        taps = int(std::ceil(support)) * 2 + 1;
        start.assign(out, 0); count.assign(out, 0); weight.assign(size_t(out) * taps, 0.f);
        for (int o = 0; o < out; ++o) {
            const double centre = (o + 0.5) * scale;
            const int lo = std::max(int(centre - support + 0.5), 0);
            const int hi = std::min(int(centre + support + 0.5), in);
            float* w = &weight[size_t(o) * taps];
            double sum = 0;
            for (int i = lo; i < hi; ++i) {
                const double v = std::max(0.0, 1.0 - std::abs((i + 0.5 - centre) / support));
                w[i - lo] = float(v); sum += v;
            }
            for (int i = 0; i < hi - lo; ++i) w[i] = float(w[i] / sum);
            start[o] = lo; count[o] = hi - lo;
        }
    }
};

// One pixel as four floats (R, G, B, unused), so all channels are computed together
typedef float Pixel __attribute__((vector_size(16)));
typedef int32_t PixelInt __attribute__((vector_size(16)));

struct Scratch {  // reused by each thread, so there is no allocation per photo
    Filter fx, fy;
    std::vector<Pixel> line, rows, square, turned;
};

// Pillow rounds to whole levels after each pass; values are already within 0..255
inline Pixel round8(Pixel v) {
    return __builtin_convertvector(__builtin_convertvector(v + 0.5f, PixelInt), Pixel);
}

// Interleaved RGB bytes (h, w, 3) to an n x n square of pixels
void resize(const uint8_t* src, int h, int w, int n, Scratch& s) {
    s.fx.build(w, n); s.fy.build(h, n);
    s.line.resize(w); s.rows.resize(size_t(h) * n); s.square.resize(size_t(n) * n);
    for (int y = 0; y < h; ++y) {
        const uint8_t* in = src + size_t(y) * w * 3;
        Pixel* line = s.line.data();
        for (int x = 0; x < w; ++x) line[x] = Pixel{float(in[x * 3]), float(in[x * 3 + 1]), float(in[x * 3 + 2]), 0.f};
        Pixel* out = &s.rows[size_t(y) * n];
        for (int x = 0; x < n; ++x) {
            const float* wt = &s.fx.weight[size_t(x) * s.fx.taps];
            const Pixel* p = line + s.fx.start[x];
            Pixel v = wt[0] * p[0];
            for (int i = 1, k = s.fx.count[x]; i < k; ++i) v += wt[i] * p[i];
            out[x] = round8(v);
        }
    }
    for (int y = 0; y < n; ++y) {
        const float* wt = &s.fy.weight[size_t(y) * s.fy.taps];
        const Pixel* in = &s.rows[size_t(s.fy.start[y]) * n];
        Pixel* out = &s.square[size_t(y) * n];
        const int k = s.fy.count[y];
        for (int x = 0; x < n; ++x) {
            Pixel v = wt[0] * in[x];
            for (int i = 1; i < k; ++i) v += wt[i] * in[size_t(i) * n + x];
            out[x] = round8(v);
        }
    }
}

// Flips and a rotation about the centre in one bilinear pass; outside the photo is black
void turn(int n, float radians, bool flip_x, bool flip_y, Scratch& s) {
    s.turned.resize(s.square.size());
    const float c = std::cos(radians), d = std::sin(radians), mid = (n - 1) * 0.5f;
    const float gx = flip_x ? -1.f : 1.f, gy = flip_y ? -1.f : 1.f, end = float(n - 1);
    for (int y = 0; y < n; ++y) {
        const float dy = y - mid;
        for (int x = 0; x < n; ++x) {
            const float dx = x - mid;
            const float sx = gx * (c * dx + d * dy) + mid, sy = gy * (c * dy - d * dx) + mid;
            Pixel& out = s.turned[size_t(y) * n + x];
            if (sx < 0 || sy < 0 || sx > end || sy > end) { out = Pixel{0, 0, 0, 0}; continue; }
            const int x0 = std::min(int(sx), n - 2), y0 = std::min(int(sy), n - 2);
            const float fx = sx - x0, fy = sy - y0;
            const Pixel* p = &s.square[size_t(y0) * n + x0];
            const Pixel top = p[0] + fx * (p[1] - p[0]), low = p[n] + fx * (p[n + 1] - p[n]);
            out = top + fy * (low - top);
        }
    }
    s.square.swap(s.turned);
}

const float LUMA[3] = {0.299f, 0.587f, 0.114f};

void multiply(const float a[9], const float b[9], float out[9]) {
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
}

}  // namespace

struct Augment {
    int32_t enabled, flip_x, flip_y, grey;
    float radians, brightness, contrast, saturation, hue;  // hue in radians
    int32_t erase_x, erase_y, erase_w, erase_h;
};

// src: interleaved RGB (h, w, 3). out: normalised floats (3, n, n). Returns 0 on success.
API int prepare(const uint8_t* src, int h, int w, int n, const float* mean, const float* std_,
                const Augment* aug, float* out) {
    if (!src || !out || h < 1 || w < 1 || n < 2) return 1;
    try {
        thread_local Scratch s;
        const size_t plane = size_t(n) * n;
        resize(src, h, w, n, s);

        // Every colour change is linear, so they combine into one matrix and offset
        float m[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, offset = 0;
        const bool on = aug && aug->enabled;
        if (on) {
            if (aug->flip_x || aug->flip_y || aug->radians != 0) turn(n, aug->radians, aug->flip_x, aug->flip_y, s);
            Pixel total{0, 0, 0, 0};
            for (int y = 0; y < n; ++y) {
                Pixel row{0, 0, 0, 0};
                for (int x = 0; x < n; ++x) row += s.square[size_t(y) * n + x];
                total += row / float(n);
            }
            const float grey = (LUMA[0] * total[0] + LUMA[1] * total[1] + LUMA[2] * total[2]) / n;
            const float k = aug->brightness * aug->contrast;
            offset = (1 - aug->contrast) * aug->brightness * grey;
            for (float& v : m) v *= k;
            // Hue: rotate the colour part around the grey axis (YIQ)
            const float u = std::cos(aug->hue), v = std::sin(aug->hue);
            const float hue[9] = {
                .299f + .701f * u + .168f * v, .587f - .587f * u + .330f * v, .114f - .114f * u - .497f * v,
                .299f - .299f * u - .328f * v, .587f + .413f * u + .035f * v, .114f - .114f * u + .292f * v,
                .299f - .300f * u + 1.25f * v, .587f - .588f * u - 1.05f * v, .114f + .886f * u - .203f * v};
            const float q = aug->grey ? 0.f : aug->saturation;
            float sat[9], t[9];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) sat[i * 3 + j] = (1 - q) * LUMA[j] + (i == j ? q : 0.f);
            multiply(sat, m, t);
            if (aug->grey) std::memcpy(m, t, sizeof m); else multiply(hue, t, m);
        }

        const float* px = reinterpret_cast<const float*>(s.square.data());
        for (int c = 0; c < 3; ++c) {
            const float *k = m + c * 3, gain = 1.f / (255.f * std_[c]), shift = mean[c] / std_[c];
            const float k0 = k[0], k1 = k[1], k2 = k[2];
            float* o = out + c * plane;
            for (size_t i = 0; i < plane; ++i) {
                float v = k0 * px[i * 4] + k1 * px[i * 4 + 1] + k2 * px[i * 4 + 2] + offset;
                v = v < 0.f ? 0.f : v; v = v > 255.f ? 255.f : v;
                o[i] = v * gain - shift;
            }
            if (on) {
                const int x1 = std::min(aug->erase_x + aug->erase_w, n), y1 = std::min(aug->erase_y + aug->erase_h, n);
                for (int y = std::max(aug->erase_y, 0); y < y1; ++y)
                    for (int x = std::max(aug->erase_x, 0); x < x1; ++x) o[size_t(y) * n + x] = 0;
            }
        }
        return 0;
    } catch (...) { return 2; }  // never let a C++ exception reach Python
}
