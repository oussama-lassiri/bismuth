#include "poly.hpp"
#include "gpu_engine.hpp"
#include "library_check.hpp"
#include <memory>

int main(int argc, char **argv) {
    auto begin = Clock::now();
    check(argc == 10, "gauge N mass id t method width memory pack");
    libraries();
    int n = std::stoi(argv[2]), slice = std::stoi(argv[5]);
    size_t stride = size_t(2) * n * n * n * n * 24;
    string id = argv[4], method = argv[6];
    bool control = method == "CPU8", smoke = n == 8;
    check((smoke || n == 24) && slice > 0 && slice < 2 * n && string(argv[7]) == "16" &&
              string(argv[8]) == "pinned" && string(argv[9]) == (control ? "parallel" : "device"),
          "shape");
    check(control || method == "FOLD8" || method == "GPU8" || method == "GPU6" || method == "GPU12",
          "method");
    omp_set_dynamic(0);
    cudaDeviceProp card{};
    cuda_ok(cudaGetDeviceProperties(&card, 0));
    if (std::getenv("REQUIRE_A100"))
        check(std::strstr(card.name, "A100") && card.major == 8 && !card.minor, "not A100");
    std::ostringstream uuid;
    for (unsigned char c : card.uuid.bytes)
        uuid << std::hex << std::setw(2) << std::setfill('0') << int(c);
    void *op = cpu_new(argv[1], n, std::stod(argv[3]));
    double cpu_ms = elapsed(begin);
    auto alloc = Clock::now();
    Buffer b(stride * 16, true), x(stride * 16, true);
    double alloc_ms = elapsed(alloc);
    auto start = Clock::now();
    {
        std::unique_ptr<Engine> cpu;
        std::unique_ptr<DeviceEngine> gpu;
        if (control)
            cpu = std::make_unique<Engine>(op, stride, true, true, smoke);
        else
            gpu = std::make_unique<DeviceEngine>(
                op, method == "FOLD8" ? 8 : std::stoi(method.substr(3)));
        if (smoke && gpu)
            roundtrip(gpu->ctx, b.p, x.p);
        cuda_ok(cudaDeviceSynchronize());
        double setup = elapsed(start);
        for (int pass = -1; pass <= 0; ++pass) {
            string tag = pass < 0 ? "W" + id : id;
            auto p = Clock::now();
            source(op, b, tag, pass < 0 ? 0 : slice);
            x.zero();
            auto hashes = fingerprints(b.p, stride);
            cuda_ok(cudaDeviceSynchronize());
            double prep = elapsed(p);
            auto result = control ? cpu->run(b, x) : gpu->solve(b.p, x.p, method == "FOLD8");
            double since = elapsed(begin);
            std::ostringstream row;
            row << std::setprecision(17) << "{\"id\":\"" << tag << "\",\"pass\":" << pass
                << ",\"gpu_uuid\":\"" << uuid.str() << "\",\"cpu_setup_ms\":" << cpu_ms
                << ",\"canonical_alloc_ms\":" << alloc_ms << ",\"setup_ms\":" << setup
                << ",\"prep_ms\":" << prep << ",\"elapsed_ms\":" << since
                << ",\"delivery_ms\":" << result.delivery << ",\"api_ms\":" << result.api
                << ",\"pack_ms\":" << result.pack << ",\"unpack_ms\":" << result.unpack
                << result.details;
            verify(op, stride, x, b, smoke, row);
            check(fingerprints(b.p, stride) == hashes, "input changed");
            row << ",\"input\":\"" << batch_hash(hashes) << "\",\"lanes\":[";
            for (int j = 0; j < 16; ++j)
                row << (j ? ",\"" : "\"") << hex_digest(hashes[j]) << '"';
            rusage usage{};
            getrusage(RUSAGE_SELF, &usage);
            std::cout << "DELIVERY " << row.str() << "],\"output\":\""
                      << batch_hash(fingerprints(x.p, stride))
                      << "\",\"peak_kib\":" << usage.ru_maxrss << "}" << std::endl;
        }
    }
    cpu_free(op);
    std::cout << "VISIT COMPLETE" << std::endl;
}
