#include <vector>
#include <complex>
#include <algorithm>
using Z = std::complex<double>;
using List = std::vector<Z>;
bool replay_weights(const List &, const List &, const List &, List &);
struct Replay {
    List weights;
    int lane = -1, tiles = 0, shifts = 0, retries = 0;
    double train_ms = 0, residual = 0;
};
