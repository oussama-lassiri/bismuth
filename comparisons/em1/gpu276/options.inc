// The Python roster is frozen before compilation. Echo the requested settings;
// analysis separately checks QUDA's effective parameter dumps.
struct Options {
    int width, precision, recon, restart, levels, vectors, block, pre, post, coarse_pct, mma, precondition;
    void read() {
        const char *args = std::getenv("RIVAL_SETTINGS");
        check(args != nullptr, "missing settings");
        std::istringstream s(args);
        check(bool(s >> width >> precision >> recon >> restart >> levels >> vectors >> block >>
                   pre >> post >> coarse_pct >> mma >> precondition) && s.eof(), "bad settings");
        check((width == 4 || width == 8 || width == 16) &&
              (precision == 2 || precision == 4) && (recon == 8 || recon == 12 || recon == 18) &&
              levels >= 0 && levels <= 3 && mma >= 0 && mma <= 3, "unsupported profile");
        std::cout << "REQUEST " << args << std::endl;
    }
};
static Options opt;
