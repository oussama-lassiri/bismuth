// Runs PLImig's unmodified library stage by stage, in the order of its own PLImigPipeline, on raw float32 images.
// usage: plimig_race transmittance.raw retardation.raw rows columns out_prefix repeats
#include "inclination.h"
#include "maskgeneration.h"
#include "toolbox.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <omp.h>
using clk = std::chrono::steady_clock;
static cv::Mat load(const char* f, int r, int c) { cv::Mat m(r, c, CV_32FC1); std::ifstream(f, std::ios::binary).read((char*)m.data, (size_t)r * c * 4); return m; }
static void save(const std::string& f, const cv::Mat& m) { std::ofstream(f, std::ios::binary).write((const char*)m.data, m.total() * m.elemSize()); }
int main(int argc, char** argv) {
  const int rows = atoi(argv[3]), cols = atoi(argv[4]), repeats = atoi(argv[6]); const std::string out = argv[5];
  cv::setNumThreads(omp_get_max_threads());
  const cv::Mat t0 = load(argv[1], rows, cols), r0 = load(argv[2], rows, cols);
  FILE* log = fopen((out + ".times").c_str(), "w");
  std::cout.setstate(std::ios::failbit); // its progress messages
  for (int k = 0; k < repeats; ++k) {
    auto t = std::make_shared<cv::Mat>(t0.clone()), r = std::make_shared<cv::Mat>(r0.clone());
    auto start = clk::now(), last = start;
    auto lap = [&](const char* n) { auto now = clk::now(); fprintf(log, "%d %s %.6f\n", k, n, std::chrono::duration<double>(now - last).count()); last = clk::now(); };
    PLImg::MaskGeneration g; PLImg::Inclination inc;
    auto med = PLImg::cuda::filters::medianFilter(t); lap("median");
    g.setModalities(r, med);
    g.removeBackground(); lap("background");
    float tb = g.T_back(), tr = g.T_ref(); lap("reference");
    float tt = g.T_thres(), rt = g.R_thres(); lap("thresholds");
    auto mask = g.fullMask(); lap("masks");
    auto prob = g.probabilityMask(); lap("probability");
    auto no = g.noNerveFiberMask(); lap("no_fibres");
    auto med2 = PLImg::cuda::filters::medianFilterMasked(t, mask); lap("masked_median");
    inc.setModalities(med2, r, prob, mask);
    auto i = inc.inclination(); lap("inclination");
    auto s = inc.saturation(); lap("saturation");
    fprintf(log, "%d total %.6f\n", k, std::chrono::duration<double>(clk::now() - start).count());
    fprintf(log, "%d value T_back %.9g T_ref %.9g T_thres %.9g R_thres %.9g T_c %.9g T_M %.9g R_refHM %.9g R_refLM %.9g\n", k, tb, tr, tt, rt, inc.T_c(), inc.T_M(), inc.R_refHM(), inc.R_refLM());
    fflush(log);
    if (k == 0) { save(out + ".median", *med); save(out + ".mask", *mask); save(out + ".nofibres", *no); save(out + ".median2", *med2); save(out + ".inclination", *i); save(out + ".saturation", *s); save(out + ".retardation", *r); }
    save(out + ".probability" + std::to_string(k), *prob);
  }
}
