#ifdef USE_QUDA
#include "rival.hpp"
#else
#include "poly.hpp"
#endif
#include <filesystem>
static void libraries() {
    std::ifstream maps("/proc/self/maps");
    string line;
    for (const char *key : {"EXPECT_ENGINE", "EXPECT_CXX"}) {
        const char *path = std::getenv(key);
        if (!path)
            continue; // standalone development only
        maps.clear();
        maps.seekg(0);
        bool found = false;
        while (std::getline(maps, line)) {
            auto pos = line.find('/');
            if (pos != string::npos &&
                line.substr(pos) == std::filesystem::canonical(path).string()) {
                found = true;
                break;
            }
        }
        check(found, string("runtime mismatch: ") + path);
        std::cout << "LOADED " << line << std::endl;
    }
}

int main(int argc, char **argv) {
    auto begin = Clock::now();
    check(argc == 10, "gauge N mass id t method width memory pack");
    string id = argv[4], method = argv[6];
    int n = std::stoi(argv[2]), slice = std::stoi(argv[5]), width = std::stoi(argv[7]);
    bool smoke = n == 8;
    check((smoke || n == 24) && slice > 0 && slice < 2 * n, "shape");
    double m = std::stod(argv[3]);
    size_t stride = size_t(2) * n * n * n * n * 24;
    omp_set_dynamic(0);
    cpu_set_t mask;
    check(!sched_getaffinity(0, sizeof mask, &mask) && CPU_COUNT(&mask) >= lanes, "need 16 CPUs");
    libraries();
    cudaDeviceProp card{};
    cuda_ok(cudaGetDeviceProperties(&card, 0));
    if (std::getenv("REQUIRE_A100"))
        check(std::strstr(card.name, "A100") && card.major == 8 && card.minor == 0, "not an A100");
    std::ostringstream uuid;
    for (unsigned char c : card.uuid.bytes)
        uuid << std::hex << std::setw(2) << std::setfill('0') << int(c);
    std::cout << "DEVICE " << card.name << " uuid=" << uuid.str() << std::endl;
    auto *op = cpu_new(argv[1], n, m);
    double reference = elapsed(begin);
    auto alloc = Clock::now();
    Buffer b(stride * lanes, true), x(stride * lanes, true);
    double canonical = elapsed(alloc);
    bool repeat = false;
    {
        auto setup = Clock::now();
#ifdef USE_QUDA
        Engine engine(argc, argv, op, stride, method, width, m, smoke);
#else
        bool pin = string(argv[8]) == "pinned", par = string(argv[9]) == "parallel";
        check(method == "Poly8" && width == 16, "wrong engine");
        Engine engine(op, stride, pin, par, smoke);
#ifdef TIMED
        repeat = pin && par && id.back() == '0';
#endif
#endif
        cuda_ok(cudaDeviceSynchronize());
        double setup_ms = elapsed(setup);
        std::vector<double> first;
        for (int pass = -1; pass <= (repeat ? 2 : 0); ++pass) {
            string tag = pass < 0 ? "W" + id : id;
            auto prep = Clock::now();
            source(op, b, tag, pass < 0 ? 0 : slice);
            x.zero();
            auto hashes = fingerprints(b.p, stride);
            cuda_ok(cudaDeviceSynchronize());
            double prep_ms = elapsed(prep);
            auto result = engine.run(b, x);
            double delivery = result.delivery;
            double from_start = elapsed(begin);
            std::ostringstream row;
            row << std::setprecision(17) << "{\"id\":\"" << tag << "\",\"pass\":" << pass
                << ",\"gpu_uuid\":\"" << uuid.str() << "\"" << ",\"cpu_setup_ms\":" << reference
                << ",\"canonical_alloc_ms\":" << canonical << ",\"setup_ms\":" << setup_ms
                << ",\"prep_ms\":" << prep_ms << ",\"elapsed_ms\":" << from_start
                << ",\"pack_ms\":" << result.pack << ",\"api_ms\":" << result.api
                << ",\"unpack_ms\":" << result.unpack << ",\"delivery_ms\":" << delivery
                << result.details;
            verify(op, stride, x, b, smoke, row);
            check(fingerprints(b.p, stride) == hashes, "input changed");
            row << ",\"input\":\"" << batch_hash(hashes) << "\",\"lanes\":[";
            for (int j = 0; j < lanes; j++)
                row << (j ? ",\"" : "\"") << hex_digest(hashes[j]) << '"';
            row << "],\"output\":\"" << batch_hash(fingerprints(x.p, stride)) << '"';
            if (repeat && pass == 0)
                first.assign(x.p, x.p + x.count);
            if (pass > 0) {
                std::array<double, lanes> diff;
#pragma omp parallel for num_threads(16)
                for (int j = 0; j < lanes; j++)
                    diff[j] = relative(x.p + j * stride, first.data() + j * stride, stride);
                row << ",\"repeat_delta\":" << numbers(diff);
            }
            rusage usage{};
            getrusage(RUSAGE_SELF, &usage);
            std::cout << "DELIVERY " << row.str() << ",\"peak_kib\":" << usage.ru_maxrss << "}"
                      << std::endl;
        }
#ifdef TIMED
        engine.copy_test();
#endif
    }
    cpu_free(op);
    std::cout << "VISIT COMPLETE" << std::endl;
}
