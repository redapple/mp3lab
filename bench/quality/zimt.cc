// zimt ref.f32 test.f32... : aligned 48 kHz stereo, interleaved f32.
// Per test, one line: Zimtohrli MOS, from the RMS of the distance over the channels as in its compare
// tool. Its memory grows with the square of the length, so files over 15 s are cut in pieces of about 10 s
// and the MOS is their mean.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

#include "zimt/mos.h"
#include "zimt/zimtohrli.h"

using Channel = std::vector<float>;

static void read(const char* path, Channel out[2]) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    size_t n = size_t(f.tellg()) / 8;
    f.seekg(0);
    std::vector<float> a(2 * n);
    f.read(reinterpret_cast<char*>(a.data()), n * 8);
    for (int c = 0; c < 2; c++) {
        out[c].resize(n);
        for (size_t i = 0; i < n; i++) out[c][i] = a[2 * i + c];
    }
}

int main(int argc, char** argv) {
    zimtohrli::Zimtohrli z;
    z.full_scale_sine_db = 80;  // the default of its compare tool
    Channel ref[2], test[2];
    read(argv[1], ref);
    for (int i = 2; i < argc; i++) {
        read(argv[i], test);
        size_t n = std::min(ref[0].size(), test[0].size());
        size_t pieces = std::max<size_t>(1, (n + 240000) / 480000);
        double mos = 0;
        for (size_t p = 0; p < pieces; p++) {
            size_t from = n * p / pieces, size = n * (p + 1) / pieces - from;
            double sum = 0;
            for (int c = 0; c < 2; c++) {
                auto a = z.Analyze(zimtohrli::Span<const float>(ref[c].data() + from, size));
                auto b = z.Analyze(zimtohrli::Span<const float>(test[c].data() + from, size));
                double d = z.Distance(a, b);
                sum += d * d;
            }
            mos += zimtohrli::MOSFromZimtohrli(std::sqrt(sum / 2));
        }
        printf("%.4f\n", mos / pieces);
    }
}
