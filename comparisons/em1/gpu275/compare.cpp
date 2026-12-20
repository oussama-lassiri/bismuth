#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// Table is [sink time][source column][sink spin and vector][real/imag].
// Stream once, accumulating a separate norm for each of the 800 sources.
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int times = std::stoi(argv[1]);
    if (times != 16 && times != 32 && times != 48)
        return 2;
    std::ifstream x(argv[2], std::ios::binary), y(argv[3], std::ios::binary);
    std::array<double, 800> norm{}, diff{};
    std::vector<double> a(800 * 1600), b(a.size());
    for (int t = 0; t < times; t++) {
        if (!x.read((char *)a.data(), a.size() * 8) || !y.read((char *)b.data(), b.size() * 8))
            throw std::runtime_error("incomplete report");
        for (size_t i = 0; i < a.size(); i++) {
            double d = a[i] - b[i];
            norm[i / 1600] += a[i] * a[i];
            diff[i / 1600] += d * d;
        }
    }
    if (x.peek() != EOF || y.peek() != EOF)
        throw std::runtime_error("trailing data");
    double worst = 0;
    for (int col = 0; col < 800; col++) {
        if (!(norm[col] > 0) || !std::isfinite(norm[col]) || !std::isfinite(diff[col]))
            throw std::runtime_error("invalid column");
        worst = std::max(worst, std::sqrt(diff[col] / norm[col]));
    }
    printf("%.17g\n", worst);
    return worst <= 1e-8 ? 0 : 1;
}
