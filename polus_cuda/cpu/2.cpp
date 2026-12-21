// Вариант на основе 2.cpp. Старт и ожидание запросов измеряются раздельно.
// Опция OpenMP делит между нитями строки в каждом из локальных циклов.
#include "../timings.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

std::size_t index(int i, int j, int k, int ny, int nz) {
    return (static_cast<std::size_t>(i) * (ny + 2) + j) * (nz + 2) + k;
}

double exact_sol(double sinx, double siny, double sinz, double time_factor) {
    return sinx * siny * sinz * time_factor;
}

void start_exchange(
    std::vector<double>& u, int nx, int ny, int nz,
    int minus[3], int plus[3], MPI_Datatype face[3],
    MPI_Comm comm, MPI_Request requests[12]
) {
    int local[3] = {nx, ny, nz};
    int n_requests = 0;

    for (int d = 0; d < 3; ++d) {
        int high[3] = {1, 1, 1};
        int low[3] = {1, 1, 1};
        high[d] = local[d] + 1;
        low[d] = 0;

        MPI_Irecv(
            &u[index(high[0], high[1], high[2], ny, nz)],
            1, face[d], plus[d], 2 * d,
            comm, &requests[n_requests++]
        );

        MPI_Irecv(
            &u[index(low[0], low[1], low[2], ny, nz)],
            1, face[d], minus[d], 2 * d + 1,
            comm, &requests[n_requests++]
        );

        MPI_Isend(
            &u[index(1, 1, 1, ny, nz)],
            1, face[d], minus[d], 2 * d,
            comm, &requests[n_requests++]
        );

        high[d] = local[d];

        MPI_Isend(
            &u[index(high[0], high[1], high[2], ny, nz)],
            1, face[d], plus[d], 2 * d + 1,
            comm, &requests[n_requests++]
        );
    }
}

int finish_exchange(
    MPI_Request requests[12], int minus[3], int plus[3], MPI_Comm comm, int rank
) {
    int success = MPI_Waitall(
        12, requests, MPI_STATUSES_IGNORE
    );

    if (success != MPI_SUCCESS) {
        MPI_Abort(comm, success);
    }

    int n_exchanges = 0;

    for (int d = 0; d < 3; ++d) {
        n_exchanges +=
            (minus[d] != MPI_PROC_NULL)
            && (minus[d] != rank);

        n_exchanges +=
            (plus[d] != MPI_PROC_NULL)
            && (plus[d] != rank);
    }

    return n_exchanges;
}

int main(int argc, char* argv[]) {
    double entry = wall(), t[PHASES] = {};
    int threads = 1;
#ifdef _OPENMP
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    const char *mode = "hybrid";
#else
    MPI_Init(&argc, &argv);
    const char *mode = "mpi";
#endif
    double init = wall();
#ifdef _OPENMP
    omp_set_dynamic(0);
#pragma omp parallel
    {
#pragma omp single
        threads = omp_get_num_threads();
    }
#endif
    bool wait_first = std::getenv("WAVE_WAIT_FIRST") != NULL;
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    if (argc < 5 || argc > 7) {
        if (rank == 0) {
            std::cerr << "Usage: ./wave_mpi N Lx Ly Lz [steps] [dt]\n";
        }
        MPI_Finalize();
        return 1;
    }
    int N = std::atoi(argv[1]);
    double Lx = std::atof(argv[2]);
    double Ly = std::atof(argv[3]);
    double Lz = std::atof(argv[4]);
    int steps = (argc >= 6) ? std::atoi(argv[5]) : 20;
    if (N < 32 || N % 32 != 0 || steps < 1 || Lx <= 0.0 || Ly <= 0.0 || Lz <= 0.0) {
        if (rank == 0) {
            std::cerr << "Require a positive multiple of 32 for N, steps >= 1 and positive lengths.\n";
        }
        MPI_Finalize();
        return 2;
    }

    double pi = std::acos(-1.0);
    double hx = Lx / N, hy = Ly / N, hz = Lz / N;
    double ax = 1.0 / (hx * hx);
    double ay = 1.0 / (hy * hy);
    double az = 1.0 / (hz * hz);
    double dt = (argc == 7) ? std::atof(argv[6])
                            : 0.5 / std::sqrt(ax + ay + az);
    if (dt <= 0.0 || dt * dt * (ax + ay + az) > 1.0) {
        if (rank == 0) {
            std::cerr << "Invalid dt: require dt^2*(ax+ay+az) <= 1.\n";
        }
        MPI_Finalize();
        return 3;
    }
    double omega = pi * std::sqrt(4.0 / (Lx * Lx) + 4.0 / (Ly * Ly)
                                + 1.0 / (Lz * Lz));

    int dims[3] = {0, 0, 0};
    MPI_Dims_create(processes, 3, dims);
    int global[3] = {N, N, N - 1};
    if (dims[0] > global[0] || dims[1] > global[1] || dims[2] > global[2]) {
        if (rank == 0) {
            std::cerr << "Too many processes for this grid.\n";
        }
        MPI_Finalize();
        return 4;
    }
    int periods[3] = {1, 1, 0};
    MPI_Comm comm;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &comm);
    int coords[3];
    MPI_Cart_coords(comm, rank, 3, coords);

    int local[3], start[3], minus[3], plus[3];
    for (int d = 0; d < 3; ++d) {
        int base = global[d] / dims[d];
        int rest = global[d] % dims[d];
        local[d] = base + (coords[d] < rest ? 1 : 0);
        start[d] = coords[d] * base + std::min(coords[d], rest);
        MPI_Cart_shift(comm, d, 1, &minus[d], &plus[d]);
    }
    int nx = local[0], ny = local[1], nz = local[2];

    std::size_t size = static_cast<std::size_t>(nx + 2) * (ny + 2) * (nz + 2);
    std::vector<double> previous(size, 0.0), current(size, 0.0), next(size, 0.0);
    std::vector<double> sin_x(nx + 2), sin_y(ny + 2), sin_z(nz + 2);
    double stamp = wall();
    for (int i = 1; i <= nx; ++i) {
        int global_i = start[0] + i - 1;
        sin_x[i] = std::sin(2.0 * pi * (global_i * hx) / Lx + 3.0 * pi);
    }
    for (int j = 1; j <= ny; ++j) {
        int global_j = start[1] + j - 1;
        sin_y[j] = std::sin(2.0 * pi * (global_j * hy) / Ly + 2.0 * pi);
    }
    for (int k = 1; k <= nz; ++k) {
        int global_k = start[2] + k;
        sin_z[k] = std::sin(pi * (global_k * hz) / Lz);
    }

    t[TABLES] = wall() - stamp;
    int sizes[3] = {nx + 2, ny + 2, nz + 2};
    int origin[3] = {0, 0, 0};
    MPI_Datatype face[3];
    for (int d = 0; d < 3; ++d) {
        int subsizes[3] = {nx, ny, nz};
        subsizes[d] = 1;
        MPI_Type_create_subarray(3, sizes, subsizes, origin,
                                 MPI_ORDER_C, MPI_DOUBLE, &face[d]);
        MPI_Type_commit(&face[d]);
    }

    t[SETUP] = wall() - init;
    stamp = wall();
    MPI_Barrier(comm);
    double started = wall();
    t[READY] = started - stamp;
#ifdef _OPENMP
#pragma omp parallel for collapse(2)
#endif

    for (int i = 1; i <= nx; ++i) {
        for (int j = 1; j <= ny; ++j) {
            for (int k = 1; k <= nz; ++k) {
                current[index(i, j, k, ny, nz)] =
                    exact_sol(sin_x[i], sin_y[j], sin_z[k], std::cos(pi));
            }
        }
    }

    t[INITIAL] = wall() - started;
    double final_error = 0.0, maximum_error = 0.0;
    for (int step = 0; step < steps; ++step) {
        MPI_Request requests[12];

        stamp = wall();
        start_exchange(
            current, nx, ny, nz, minus, plus, face, comm, requests
        );

        t[POST] += wall() - stamp;
        double time_factor = std::cos(omega * (step + 1) * dt + pi);
        final_error = 0.0;
    
        auto compute_box = [&](
            int i0, int i1, int j0, int j1, int k0, int k1
        ) {
            if (i0 > i1 || j0 > j1 || k0 > k1) return;
            double box_error = 0.0;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) reduction(max:box_error)
#endif
            for (int i = i0; i <= i1; ++i) {
                for (int j = j0; j <= j1; ++j) {
                    for (int k = k0; k <= k1; ++k) {
                        std::size_t p = index(i, j, k, ny, nz);
                        double laplace =
                            (
                                current[index(i - 1, j, k, ny, nz)] - 2.0 * current[p]
                                + current[index(i + 1, j, k, ny, nz)]
                            ) * ax
                            + (
                                current[index(i, j - 1, k, ny, nz)] - 2.0 * current[p]
                                + current[index(i, j + 1, k, ny, nz)]
                            ) * ay
                            + (current[p - 1] - 2.0 * current[p] + current[p + 1]) * az;
                        if (step == 0) {
                            next[p] = current[p] + 0.5 * dt * dt * laplace;
                        } else {
                            next[p] = 2.0 * current[p] - previous[p] + dt * dt * laplace;
                        }
                        double exact = exact_sol(sin_x[i], sin_y[j], sin_z[k], time_factor);
                        box_error = std::max(
                            box_error, std::abs(next[p] - exact)
                        );
                    }
                }
            }
            final_error = std::max(final_error, box_error);
        };

        stamp = wall();
        if (!wait_first) compute_box(2, nx-1, 2, ny-1, 2, nz-1);
        if (!wait_first) t[INSIDE] += wall() - stamp;
        stamp = wall();
        finish_exchange(requests, minus, plus, comm, rank);
        t[WAIT] += wall() - stamp;
        if (wait_first) {
            stamp = wall();
            compute_box(2, nx-1, 2, ny-1, 2, nz-1);
            t[INSIDE] += wall() - stamp;
        }
        stamp = wall();
        compute_box(1, 1, 1, ny, 1, nz);
        if (nx > 1)
            compute_box(nx, nx, 1, ny, 1, nz);
        compute_box(2, nx-1, 1, 1, 1, nz);
        if (ny > 1)
            compute_box(2, nx-1, ny, ny, 1, nz);
        compute_box(2, nx-1, 2, ny-1, 1, 1);
        if (nz > 1)
            compute_box(2, nx-1, 2, ny-1, nz, nz);

        t[BORDER] += wall() - stamp;
        maximum_error = std::max(maximum_error, final_error);
        previous.swap(current);
        current.swap(next);
    }

    double errors[2] = {final_error, maximum_error}, global_errors[2] = {};
    stamp = wall();
    MPI_Reduce(errors, global_errors, 2, MPI_DOUBLE, MPI_MAX, 0, comm);
    t[COLLECT] = wall() - stamp;
    t[SOLVE] = wall() - started;
    t[EXCHANGE] = t[POST] + t[WAIT];
    t[UPDATE] = t[INSIDE] + t[BORDER];
    stamp = wall();
    for (int d = 0; d < 3; ++d) MPI_Type_free(&face[d]);
    MPI_Comm_free(&comm);
    std::vector<double>().swap(previous);
    std::vector<double>().swap(current);
    std::vector<double>().swap(next);
    std::vector<double>().swap(sin_x);
    std::vector<double>().swap(sin_y);
    std::vector<double>().swap(sin_z);
    t[RELEASE] = wall() - stamp;
    t[TOTAL] = wall() - init;
    double slow[PHASES];
    MPI_Reduce(t, slow, PHASES, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    double closing = wall();
    MPI_Finalize();
    double done = wall();
    if (rank == 0) {
        std::printf("mode %s%s\nN %d\nLx %.17g\nLy %.17g\nLz %.17g\nsteps %d\n"
                    "dt %.17g\nT %.17g\nprocesses %d\nthreads %d\ngpus 0\nruns 1\n"
                    "dims %d,%d,%d\nerror_final %.17g\nerror_max %.17g\n",
                    mode,wait_first ? "_wait" : "",N,Lx,Ly,Lz,steps,dt,steps*dt,
                    processes,threads,dims[0],dims[1],dims[2],global_errors[0],global_errors[1]);
        print_times(slow,init-entry,done-closing,done-entry);
    }
    return 0;
}
