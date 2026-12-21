// Validation only. Stream three tiles from the target basis without uploading it all.
#include "gpu_engine.hpp"
#include "library_check.hpp"
#include "check_slice.hpp"

extern "C" void replay_boundary(void *, bool);

int main() {
    libraries();
    constexpr size_t n = 24, v = n * n * n, stride = 2 * n * v * 24;
    std::ifstream basis("basis24", std::ios::binary);
    Buffer b(stride * 16, true), x(stride * 16, true);
    std::vector<double> vec(6 * v);
    for (int degree : {6, 12}) {
        auto op = cpu_new("0x526601", n, degree == 6 ? 0.15 : -0.33);
        {
            DeviceEngine engine(op, degree);
            replay_boundary(engine.ctx, true);
            for (auto [time, first] : {std::pair{24, 0}, {0, 384}, {47, 784}}) {
                b.zero();
                for (int j = 0; j < 16; ++j) {
                    int col = first + j;
                    basis.seekg((time * 200 + col % 200) * vec.size() * sizeof(double));
                    check(bool(basis.read((char *)vec.data(), vec.size() * sizeof(double))),
                          "short basis");
                    for (int i = 0; i < int(v); ++i)
                        std::copy_n(&vec[i * 6], 6,
                                    b.p + j * stride + 24 * site_of(n, time, i) + 6 * (col / 200));
                }
                std::cout << "TRANSFER tag=" << degree << " t=" << time << " first=" << first
                          << std::endl;
                auto result = engine.solve(b.p, x.p);
                std::cout << result.details << std::endl;
                std::ostringstream log;
                verify(op, stride, x, b, false, log);
                check(result.details.find("\"switches\":0,") != std::string::npos, "fallback");
                replay_boundary(engine.ctx, false);
            }
        }
        cpu_free(op);
    }
    std::cout << "TRANSFER PASS" << std::endl;
}
