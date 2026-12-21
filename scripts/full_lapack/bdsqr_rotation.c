/* Only translated CBDSQR uses this bridge. Compute each Givens rotation
 * in double precision, then round the coefficients and norm once. */
extern void dlartg_(double *f, double *g, double *cs, double *sn, double *r);

__attribute__((visibility("hidden")))
void bismuth_f2c_cbdsqr_lartg_(float *f, float *g, float *cs, float *sn, float *r) {
    double df = *f, dg = *g;
    double dcs, dsn, dr;
    dlartg_(&df, &dg, &dcs, &dsn, &dr);
    *cs = (float)dcs;
    *sn = (float)dsn;
    *r = (float)dr;
}
