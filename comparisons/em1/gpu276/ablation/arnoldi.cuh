// Q in complex BLAS order. The existing one-lane teacher uses alternating
// component planes, so raw casts of its spinor to cuDoubleComplex are invalid.
bool harmonic(const List &, int, int, List &, List &);

template<bool pack>
__global__ void gm_layout(int h, double *soa, double2 *packed, double scale) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=12*h) return;
    int i=j+(j/h)*h;
    if constexpr(pack) packed[j]={soa[i]*scale,soa[i+h]*scale};
    else {
        soa[i]=packed[j].x*scale;
        soa[i+h]=packed[j].y*scale;
    }
}

struct Arnoldi {
    double2 *q=nullptr;
    cublasHandle_t handle=nullptr;
    ~Arnoldi() {
        if (handle) cublasDestroy(handle);
        if (q) gpu_ok(cudaFree(q));
    }
};
static void blas_ok(cublasStatus_t status) {
    if (status!=CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr,"Arnoldi cuBLAS error %d\n",int(status));
        abort();
    }
}
