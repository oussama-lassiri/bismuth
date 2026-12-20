#include "common.hpp"
#include "gauge.hpp"
#include "command_line_params.h"
#include "gauge_utils.h"
#include "host_utils.h"
#include <quda.h>
#include <tune_quda.h>
#include "quda-select.inc"

struct Engine {
    LatticeMap lat;
    QudaInvertParam solver;
    QudaMultigridParam mg;
    QudaInvertParam coarse;
    int width;
    double setup_ms = 0, agreement;
    Engine(int argc, char **argv, void *op, size_t stride, const string &method, int w, double m,
           bool smoke)
        : lat(argv[1]), width(w) {
        check(lat.volume * 24 == int(stride), "gauge dimensions");
        Rival kind = method == "MG" ? Rival::MG : method == "GCR" ? Rival::GCR : Rival::BiCGStab;
        check(method == "MG" || method == "BiCGStab" || method == "GCR", "unknown solver");
        check(w == 1 || w == 4 || w == 16, "wrong tile");
        tdim = lat.dims[0];
        xdim = lat.dims[1];
        ydim = lat.dims[2];
        zdim = lat.dims[3];
        configure(kind, m);
        initComms(argc, argv, gridsize_from_cmdline);
        initQuda(0);
        auto gauge = newQudaGaugeParam();
        setWilsonGaugeParam(gauge);
        setDims(gauge.X);
        solver = make_solver(kind, 1);
        auto required = string(std::getenv("CHARM_QUDA")) == "HALF"
                            ? QUDA_HALF_PRECISION : QUDA_SINGLE_PRECISION;
        solver.cuda_prec_refinement_sloppy = required;
        solver.clover_cuda_prec_refinement_sloppy = required;
        if (kind == Rival::MG) {
            mg = newQudaMultigridParam();
            coarse = newQudaInvertParam();
            mg.invert_param = &coarse;
            for (int i = 0; i < mg_levels; i++)
                mg.eig_param[i] = nullptr;
            setMultigridParam(mg);
        }
        check(solver.dirac_order == QUDA_DIRAC_ORDER &&
                  solver.input_location == QUDA_CPU_FIELD_LOCATION &&
                  solver.output_location == QUDA_CPU_FIELD_LOCATION &&
                  solver.cpu_prec == QUDA_DOUBLE_PRECISION &&
                  solver.cuda_prec == QUDA_DOUBLE_PRECISION &&
                  solver.cuda_prec_sloppy == required &&
                  solver.cuda_prec_refinement_sloppy == required &&
                  solver.clover_cuda_prec == QUDA_DOUBLE_PRECISION &&
                  solver.clover_cuda_prec_sloppy == required &&
                  solver.clover_cuda_prec_refinement_sloppy == required &&
                  gauge.cuda_prec == QUDA_DOUBLE_PRECISION &&
                  gauge.cuda_prec_sloppy == required &&
                  gauge.cuda_prec_refinement_sloppy == required &&
                  gauge.reconstruct_refinement_sloppy == QUDA_RECONSTRUCT_12 &&
                  solver.gamma_basis == QUDA_OPENQCD_GAMMA_BASIS && solver.gcrNkrylov == 8 &&
                  solver.reliable_delta == 0.1 && gauge.reconstruct == QUDA_RECONSTRUCT_NO &&
                  gauge.reconstruct_sloppy == QUDA_RECONSTRUCT_12 &&
                  solver.solve_type == QUDA_DIRECT_PC_SOLVE &&
                  solver.solution_type == QUDA_MAT_SOLUTION &&
                  solver.matpc_type == QUDA_MATPC_EVEN_EVEN && solver.tol == target &&
                  solver.inv_type ==
                      (kind == Rival::BiCGStab ? QUDA_BICGSTAB_INVERTER : QUDA_GCR_INVERTER) &&
                  solver.inv_type_precondition ==
                      (kind == Rival::MG ? QUDA_MG_INVERTER : QUDA_INVALID_INVERTER),
              "unexpected QUDA contract");
        std::array<void *, 4> links;
        for (int i = 0; i < 4; i++)
            links[i] = lat.links[i].data();
        loadGaugeQuda(links.data(), &gauge);
        loadCloverQuda(nullptr, nullptr, &solver);
        Field x(stride), b(stride), y(stride);
        for (size_t i = 0; i < stride; i++)
            x[i] = double((i * 71) % 257) - 128;
        cpu_apply(op, x.data(), b.data());
        MatQuda(y.data(), x.data(), &solver);
        agreement = relative(y.data(), b.data(), stride);
        std::cout << "MAT disagreement=" << agreement << std::endl;
        check(good(agreement), "incompatible operators");
        if (smoke) {
            // Isolate t=0 sources. At t=T-1 the whole image is then a seam hop:
            // reversing just that sign simulates a periodic instead of anti-periodic seam.
            std::fill(x.begin(), x.end(), 0.);
            for (int z = 0; z < zdim; z++)
                for (int yy = 0; yy < ydim; yy++)
                    for (int xx = 0; xx < xdim; xx++) {
                        int site = lat.index[(xx * ydim + yy) * zdim + z];
                        for (int c = 0; c < 24; c++)
                            x[site * 24 + c] = 1 + c;
                    }
            MatQuda(y.data(), x.data(), &solver);
            cpu_apply(op, x.data(), b.data());
            check(good(relative(y.data(), b.data(), stride)), "seam mismatch");
            for (int i = lat.volume - lat.volume / tdim; i < lat.volume; i++)
                for (int c = 0; c < 24; c++)
                    b[lat.index[i] * 24 + c] *= -1;
            check(relative(y.data(), b.data(), stride) > target, "sign control");
        }
        if (kind == Rival::MG) {
            auto t = Clock::now();
            solver.preconditioner = newMultigridQuda(&mg);
            cuda_ok(cudaDeviceSynchronize());
            setup_ms = elapsed(t);
            check(solver.preconditioner != nullptr, "no hierarchy");
            printQudaMultigridParam(&mg);
        }
        solver.num_src = solver.num_src_per_sub_partition = width;
        printQudaGaugeParam(&gauge);
        printQudaInvertParam(&solver);
    }
    Results run(Buffer &b, Buffer &x) {
        auto start = Clock::now();
        size_t stride = b.count / lanes;
        void *in[lanes], *out[lanes];
        for (int i = 0; i < lanes; i++) {
            in[i] = b.p + i * stride;
            out[i] = x.p + i * stride;
        }
        std::array<double, lanes> errors;
        std::vector<int> iters;
        iters.reserve(lanes / width);
        auto before = quda::getTuneCache().size();
        auto t = Clock::now();
        for (int j = 0; j < lanes; j += width) {
            std::fill_n(solver.true_res, width, NAN);
            solver.iter = 0;
            if (width == 1)
                invertQuda(out[j], in[j], &solver);
            else
                invertMultiSrcQuda(out + j, in + j, &solver);
            iters.push_back(solver.iter);
            for (int k = 0; k < width; k++) {
                double r = solver.true_res[k];
                if (!good(r))
                    std::cerr << "invalid true_res lane=" << j + k << " value=" << r << std::endl;
                check(good(r), "QUDA missing or failed residual");
                errors[j + k] = r;
            }
        }
        cuda_ok(cudaDeviceSynchronize());
        Results r;
        r.api = elapsed(t);
        r.delivery = elapsed(start);
        std::ostringstream s;
        s << std::setprecision(17) << ",\"true_res\":" << numbers(errors)
          << ",\"iter\":" << numbers(iters) << ",\"agreement\":" << agreement
          << ",\"mg_setup_ms\":" << setup_ms << ",\"tune_entries_before\":" << before
          << ",\"tune_entries_after\":" << quda::getTuneCache().size() << ",\"internal_ms\":null";
        r.details = s.str();
        return r;
    }
    ~Engine() {
        if (solver.preconditioner)
            destroyMultigridQuda(solver.preconditioner);
        freeCloverQuda();
        freeGaugeQuda();
        endQuda();
        finalizeComms();
    }
};
