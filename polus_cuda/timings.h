#ifndef WAVE_TIMINGS_H
#define WAVE_TIMINGS_H

#include <chrono>
#include <cstdio>

// Эти часы можно читать до MPI_Init и после MPI_Finalize.
inline double wall() {
    typedef std::chrono::steady_clock Clock;
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

enum Phase {
    SETUP, TABLES, TABLE_H2D, ZERO, READY, INITIAL, PERIODIC, PACK, FACE_D2H,
    EXCHANGE, FACE_H2D, UNPACK, UPDATE, ERROR_LINES, ERROR_REDUCE, ERROR_D2H,
    CPU_MAX, COLLECT, SOLVE, RELEASE, TOTAL, POST, WAIT, INSIDE, BORDER, H2D, D2H, PHASES
};

inline void print_times(const double *t, double mpi_init, double mpi_end, double elapsed) {
    const char *name[PHASES] = {
        "setup_s", "tables_s", "tables_h2d_s", "zero_s", "barrier_s",
        "initial_s", "periodic_s", "pack_s", "faces_d2h_s", "mpi_exchange_s",
        "faces_h2d_s", "unpack_s", "update_s", "error_lines_s", "error_reduce_s",
        "error_d2h_s", "cpu_max_s", "mpi_errors_s", "time_s", "release_s", "total_s",
        "mpi_post_s", "mpi_wait_s", "inside_s", "border_s", "h2d_s", "d2h_s"
    };
    for (int i = 0; i < PHASES; ++i)
        std::printf("%-19s %.12g\n", name[i], t[i]);
    std::printf("mpi_init_root_s     %.12g\nmpi_finalize_root_s %.12g\nwall_root_s         %.12g\n",
                mpi_init, mpi_end, elapsed);
}

#endif
