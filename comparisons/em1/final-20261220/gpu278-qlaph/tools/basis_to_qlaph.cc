// basis_to_qlaph.cc: numpy-free twin of basis_to_qlaph.py (byte-identical output, checked by
// tools/test_converter.sh). For cluster nodes whose python3 has no numpy.
//   g++ -O2 -std=c++17 -o basis_to_qlaph basis_to_qlaph.cc
//   basis_to_qlaph BASIS n T nv_in STUB [--nev N] [--stout-iter 0] [--stout-rho 0.0] [--sigma 1.0]
// Input: LE f64 [t][vector][xyz][colour][re,im], xyz=(x*n+y)*n+z. Output: STUB_level.k IOMap files
// (see basis_to_qlaph.py for the format). --stout-rho/--sigma are copied into the header as given,
// so pass them exactly as the task XML spells them (Python's repr: 0.0, 1.0, 0.1, ...).
// Assumes a little-endian host (x86_64).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static void die(const std::string& m) { fprintf(stderr, "basis_to_qlaph: %s\n", m.c_str()); exit(1); }

static void put(std::vector<char>& b, const void* p, size_t n) {
  b.insert(b.end(), (const char*)p, (const char*)p + n);
}

int main(int argc, char** argv) {
  if (argc < 6) die("usage: BASIS n T nv_in STUB [--nev N] [--stout-iter I] [--stout-rho R] [--sigma S]");
  const char* basis = argv[1];
  const long n = atol(argv[2]), T = atol(argv[3]), nvin = atol(argv[4]);
  std::string stub = argv[5], iter = "0", rho = "0.0", sigma = "1.0";
  long nev = nvin;
  for (int i = 6; i < argc; i += 2) {
    if (i + 1 >= argc) die("missing value");
    std::string o = argv[i], v = argv[i + 1];
    if (o == "--nev") nev = atol(v.c_str());
    else if (o == "--stout-iter") iter = v;
    else if (o == "--stout-rho") rho = v;
    else if (o == "--sigma") sigma = v;
    else die("unknown option " + o);
  }
  if (n <= 0 || T <= 0 || nvin <= 0 || nev <= 0 || nev > nvin) die("bad sizes");
  const long v3 = n * n * n, site = 48;  // 3 colours x complex double
  struct stat st;
  if (stat(basis, &st) != 0) die("cannot stat basis");
  if ((long)st.st_size != T * nvin * v3 * site) die("basis size mismatch");
  FILE* in = fopen(basis, "rb");
  if (!in) die("cannot open basis");

  const uint32_t head6[6] = {4, (uint32_t)n, (uint32_t)n, (uint32_t)n, (uint32_t)T, 48};
  const uint64_t payload = sizeof head6 + (uint64_t)T * v3 * site;
  std::vector<char> slice(v3 * site), field(T * v3 * site);
  for (long k = 0; k < nev; ++k) {
    for (long t = 0; t < T; ++t) {
      if (fseek(in, ((t * nvin + k) * v3) * site, SEEK_SET) != 0) die("seek");
      if (fread(slice.data(), 1, slice.size(), in) != slice.size()) die("read");
      char* out = field.data() + t * v3 * site;
      for (long x = 0; x < n; ++x)
        for (long y = 0; y < n; ++y)
          for (long z = 0; z < n; ++z)
            memcpy(out + ((z * n + y) * n + x) * site, slice.data() + ((x * n + y) * n + z) * site, site);
    }
    std::string h = "<LaphEigenvectors><GluonStoutSmearingInfo><LinkIterations>" + iter +
                    "</LinkIterations><LinkStapleWeight>" + rho +
                    "</LinkStapleWeight></GluonStoutSmearingInfo><GaugeConfigurationInfo><Note>converted by "
                    "basis_to_qlaph.py; not checked by quda_laph</Note></GaugeConfigurationInfo>"
                    "<QuarkLaphSmearingInfo><LaphSigmaCutoff>" + sigma +
                    "</LaphSigmaCutoff><NumberLaphEigvecs>" + std::to_string(nev) +
                    "</NumberLaphEigvecs></QuarkLaphSmearingInfo><Level>" + std::to_string(k) +
                    "</Level></LaphEigenvectors>";
    std::vector<char> b;
    std::string id = "Laph--SmearedQuarkLevelFile";
    id.resize(32, ' ');
    b.push_back('L');
    put(b, id.data(), 32);
    const uint64_t data_start = b.size();  // 33
    uint64_t zero = 0;
    put(b, &zero, 8);  // map start placeholder
    b.push_back('N');
    int32_t hl = (int32_t)h.size();
    put(b, &hl, 4);
    put(b, h.data(), h.size());
    const uint64_t pos = b.size() - data_start;
    put(b, &payload, 8);
    put(b, head6, sizeof head6);
    const uint64_t mapstart = b.size() - data_start + field.size();
    std::vector<char> tail;
    uint64_t nrec = 1, ks = 4;
    uint32_t key = (uint32_t)k;
    put(tail, &nrec, 8);
    put(tail, &ks, 8);
    put(tail, &key, 4);
    put(tail, &pos, 8);
    tail.push_back('E');
    memcpy(b.data() + data_start, &mapstart, 8);

    std::string path = stub + "_level." + std::to_string(k);
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) die("cannot create " + path + " (exists?)");
    FILE* f = fdopen(fd, "wb");
    if (fwrite(b.data(), 1, b.size(), f) != b.size() || fwrite(field.data(), 1, field.size(), f) != field.size() ||
        fwrite(tail.data(), 1, tail.size(), f) != tail.size() || fclose(f) != 0)
      die("write " + path);
  }
  fclose(in);
  printf("wrote %ld files %s_level.0..%ld  (%ld^3 x %ld, double)\n", nev, stub.c_str(), nev - 1, n, T);
  return 0;
}
