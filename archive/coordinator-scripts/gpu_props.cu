#include <cstdio>
#include <cuda_runtime.h>
int main() {
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    printf("name=%s sm=%d.%d SMs=%d l2=%d MiB persistL2Max=%d MiB asyncEngines=%d maxThreadsPerSM=%d shmemPerSM=%zu KiB\n",
           p.name, p.major, p.minor, p.multiProcessorCount,
           p.l2CacheSize / (1024*1024), p.persistingL2CacheMaxSize / (1024*1024),
           p.asyncEngineCount, p.maxThreadsPerMultiProcessor, p.sharedMemPerMultiprocessor / 1024);
    return 0;
}
