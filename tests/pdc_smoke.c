#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    int provided = MPI_THREAD_SINGLE;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) {
        fputs("MPI initialization failed\n", stderr);
        return EXIT_FAILURE;
    }

    int rank;
    int ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    int threads = 0;
    int thread_sum = 0;
#pragma omp parallel reduction(+:threads,thread_sum)
    {
        ++threads;
        thread_sum += omp_get_thread_num();
    }

    int ready = provided >= MPI_THREAD_FUNNELED && ranks == 2 && threads == 2 && thread_sum == 1;
    int all_ready;
    MPI_Allreduce(&ready, &all_ready, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!ready) {
        fprintf(stderr, "Rank %d: ranks=%d threads=%d thread_sum=%d MPI thread level=%d\n",
                rank, ranks, threads, thread_sum, provided);
    }
    if (rank == 0 && all_ready) {
        printf("PDC smoke test passed: %d MPI ranks, %d OpenMP threads per rank\n", ranks, threads);
    }
    MPI_Finalize();
    return all_ready ? EXIT_SUCCESS : EXIT_FAILURE;
}
