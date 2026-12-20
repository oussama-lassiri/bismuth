#include <cassert>
#include <algorithm>
#include <complex>
#include <cstdio>
#include <vector>
using Z = std::complex<double>;
using List = std::vector<Z>;
bool replay_weights(const List &, const List &, const List &, List &);
int main() {
    List w;
    assert(!replay_weights({}, {}, {}, w));
    assert(!replay_weights({0.}, {0.}, {1.}, w));
    assert(!replay_weights({1.}, {0.}, {NAN}, w));
    assert(!replay_weights({1.}, {0., 0.}, {1.}, w));
    assert(!replay_weights({1., 2.}, {0., NAN}, {1., 1.}, w));
    assert(replay_weights({1.}, {0.}, {1.}, w));
    assert(w.size() == 2 && w[0] == Z(1.) && w[1] == Z(1.));
    // Direct scalar BiCGStab recurrence vs product of the computed factors.
    List a = {{1.3, -.1}, {.8, .4}, {.96, .21}, {1.1, .07}};
    List b = {{0, 0}, {.21, .04}, {-.13, .27}, {.35, .03}};
    List o = {{1., -.01}, {1.2, .15}, {1.1, .07}, {.8, -.4}};
    assert(replay_weights(a, b, o, w) && w.size() == 8);
    for (Z z : List{{0., 0.}, {.1, -.3}, {2., -.3}, {.45, .2}, {1.05, .1}}) {
        Z p = 0., r = 1., y = 0.;
        for (int i = 0; i < 4; i++) {
            p = r + (i ? b[i] * (1. - o[i - 1] * z) * p : Z{});
            r = (r - a[i] * z * p) * (1. - o[i] * z);
        }
        for (auto c : w)
            y += c * (1. - z * y);
        assert(std::abs(1. - z * y - r) < 1e-11);
    }
    puts("PASS roots: complex residual identity, duplicate roots and invalid inputs");
}
