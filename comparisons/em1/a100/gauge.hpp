// Compare exported openQCD spinors with QUDA using one rank and one GPU.
// On-disk order t,x,y,z; QUDA native checkerboard order x-fastest, even first.
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using Field = std::vector<double>;
struct LatticeMap {
    std::array<int, 4> dims;
    int volume;
    std::array<Field, 4> links;
    std::vector<int> index;
    static void require(bool ok, const char *message) {
        if (!ok)
            throw std::runtime_error(message);
    }
    template <class T> void read(std::istream &in, T *v, size_t n) {
        in.read(reinterpret_cast<char *>(v), n * sizeof(T));
        require(in.good(), "short file");
    }
    explicit LatticeMap(const std::string &path) {
        std::ifstream in(path, std::ios::binary);
        read(in, dims.data(), 4);
        for (auto v : dims)
            require(v > 0 && v <= 64 && v % 2 == 0, "bad dimension");
        auto [nt, nx, ny, nz] = dims;
        volume = nt * nx * ny * nz;
        index.resize(volume);
        for (auto &u : links)
            u.resize(volume * 18);
        double plaq;
        read(in, &plaq, 1);
        std::cout << "file_plaquette=" << plaq / 3. << "\n";
        auto eo = [&](std::array<int, 4> s) {
            auto [t, x, y, z] = s;
            return (((t * nz + z) * ny + y) * nx + x) / 2 + ((t + x + y + z) & 1) * (volume / 2);
        };
        std::vector<int> seen(volume);
        int i = 0;
        for (int t = 0; t < nt; t++)
            for (int x = 0; x < nx; x++)
                for (int y = 0; y < ny; y++)
                    for (int z = 0; z < nz; z++) {
                        std::array<int, 4> here{t, x, y, z};
                        int id = eo(here);
                        require(!seen[id]++, "bad parity mapping");
                        index[i++] = id;
                        if (id < volume / 2)
                            continue;
                        for (int mu = 0; mu < 4; mu++)
                            for (int back = 0; back < 2; back++) {
                                auto from = here;
                                from[mu] = (here[mu] + dims[mu] - back) % dims[mu];
                                double *u = links[(mu + 3) % 4].data() + 18 * eo(from);
                                read(in, u, 18);
                                if (mu == 0 && from[0] == nt - 1)
                                    for (int j = 0; j < 18; j++)
                                        u[j] = -u[j];
                            }
                    }
        require(in.peek() == EOF, "unexpected gauge payload");
    }
};
