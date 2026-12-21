#include <mpi.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

std::size_t index(int i, int j, int k, int ny, int nz) {
    return (static_cast<std::size_t>(i) * (ny + 2) + j) * (nz + 2) + k;
}

double exact_sol(double sinx, double siny, double sinz, double time_factor) {
    return sinx * siny * sinz * time_factor;
}

void start_exchange(double* u, const int local[3], const int minus[3],
                    const int plus[3], const MPI_Datatype face[3],
                    MPI_Comm comm, MPI_Request requests[12]) {
    int ny = local[1], nz = local[2];
    for (int d = 0; d < 3; ++d) {
        int low[3] = {1, 1, 1};
        int high[3] = {1, 1, 1};
        low[d] = 0;
        high[d] = local[d] + 1;

        MPI_Irecv(&u[index(high[0], high[1], high[2], ny, nz)],
                  1, face[d], plus[d], 2 * d, comm, &requests[4 * d]);
        MPI_Irecv(&u[index(low[0], low[1], low[2], ny, nz)],
                  1, face[d], minus[d], 2 * d + 1, comm, &requests[4 * d + 1]);

        high[d] = local[d];
        MPI_Isend(&u[index(1, 1, 1, ny, nz)],
                  1, face[d], minus[d], 2 * d, comm, &requests[4 * d + 2]);
        MPI_Isend(&u[index(high[0], high[1], high[2], ny, nz)],
                  1, face[d], plus[d], 2 * d + 1, comm, &requests[4 * d + 3]);
    }
}

int main(int argc, char* argv[]) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    if (provided < MPI_THREAD_FUNNELED) {
        if (rank == 0) std::cerr << "MPI_THREAD_FUNNELED required.\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    omp_set_dynamic(0);

    if (argc < 5 || argc > 7) {
        if (rank == 0) {
            std::cerr << "Usage: " << argv[0] << " N Lx Ly Lz [steps] [dt]\n";
        }
        MPI_Finalize();
        return 1;
    }
    int N = std::atoi(argv[1]);
    double Lx = std::atof(argv[2]);
    double Ly = std::atof(argv[3]);
    double Lz = std::atof(argv[4]);
    int steps = (argc >= 6) ? std::atoi(argv[5]) : 20;
    if (N < 3 || steps < 1 || !(Lx > 0 && Ly > 0 && Lz > 0)) {
        if (rank == 0) std::cerr << "Require N >= 3, steps >= 1 and positive lengths.\n";
        MPI_Finalize();
        return 2;
    }

    double pi = std::acos(-1.0);
    double hx = Lx / N, hy = Ly / N, hz = Lz / N;
    double ax = 1.0 / (hx * hx);
    double ay = 1.0 / (hy * hy);
    double az = 1.0 / (hz * hz);
    double dt = (argc == 7) ? std::atof(argv[6]) : 0.5 / std::sqrt(ax + ay + az);
    double dt2 = dt * dt;
    if (!(dt > 0 && dt2 * (ax + ay + az) <= 1.0)) {
        if (rank == 0) std::cerr << "Require dt > 0 and dt^2*(ax+ay+az) <= 1.\n";
        MPI_Finalize();
        return 3;
    }
    double omega = pi * std::sqrt(4.0 / (Lx * Lx) + 4.0 / (Ly * Ly)
                                + 1.0 / (Lz * Lz));

    int dims[3] = {0, 0, 0};
    MPI_Dims_create(processes, 3, dims);
    int global[3] = {N, N, N - 1};
    if (dims[0] > global[0] || dims[1] > global[1] || dims[2] > global[2]) {
        if (rank == 0) std::cerr << "Too many processes for this grid.\n";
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

    std::size_t stride_y = nz + 2;
    std::size_t stride_x = (ny + 2) * stride_y;
    std::size_t size = (nx + 2) * stride_x;
    std::unique_ptr<double[]> previous(new double[size]);
    std::unique_ptr<double[]> current(new double[size]);
    std::unique_ptr<double[]> next(new double[size]);
    std::vector<double> sin_x(nx + 1), sin_y(ny + 1), sin_z(nz + 1);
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

    MPI_Request requests[12];
    int threads = 1;
    double started = 0.0, time_factor = 0.0;
    double final_error = 0.0, maximum_error = 0.0;

#pragma omp parallel
    {
        // Первое обращение к страницам памяти распределяем между потоками.
#pragma omp for
        for (std::size_t p = 0; p < size; ++p) {
            previous[p] = current[p] = next[p] = 0.0;
        }
#pragma omp master
        {
            threads = omp_get_num_threads();
            MPI_Barrier(comm);
            started = MPI_Wtime();
        }
#pragma omp barrier
#pragma omp for collapse(2)
        for (int i = 1; i <= nx; ++i) {
            for (int j = 1; j <= ny; ++j) {
                for (int k = 1; k <= nz; ++k) {
                    current[index(i, j, k, ny, nz)] =
                        exact_sol(sin_x[i], sin_y[j], sin_z[k], std::cos(pi));
                }
            }
        }

        for (int step = 0; step < steps; ++step) {
#pragma omp master
            {
                final_error = 0.0;
                start_exchange(current.get(), local, minus, plus, face, comm, requests);
                time_factor = std::cos(omega * (step + 1) * dt + pi);
                MPI_Waitall(12, requests, MPI_STATUSES_IGNORE);
            }
#pragma omp barrier
#pragma omp for collapse(2) reduction(max:final_error)
            for (int i = 1; i <= nx; ++i) {
                for (int j = 1; j <= ny; ++j) {
                    std::size_t offset = index(i, j, 0, ny, nz);
                    double row_error = 0.0;
#pragma omp simd reduction(max:row_error)
                    for (int k = 1; k <= nz; ++k) {
                        std::size_t p = offset + k;
                        double center = current[p];
                        double laplace =
                            (current[p - stride_x] - 2.0 * center + current[p + stride_x]) * ax
                          + (current[p - stride_y] - 2.0 * center + current[p + stride_y]) * ay
                          + (current[p - 1] - 2.0 * center + current[p + 1]) * az;
                        if (step == 0) {
                            next[p] = center + 0.5 * dt2 * laplace;
                        } else {
                            next[p] = 2.0 * center - previous[p] + dt2 * laplace;
                        }
                        double exact = exact_sol(sin_x[i], sin_y[j], sin_z[k], time_factor);
                        row_error = std::max(row_error, std::abs(next[p] - exact));
                    }
                    final_error = std::max(final_error, row_error);
                }
            }
#pragma omp master
            {
                maximum_error = std::max(maximum_error, final_error);
                previous.swap(current);
                current.swap(next);
            }
        }
    }

    double results[3] = {MPI_Wtime() - started, final_error, maximum_error};
    double maxima[3];
    MPI_Reduce(results, maxima, 3, MPI_DOUBLE, MPI_MAX, 0, comm);
    if (rank == 0) {
        std::cout << std::setprecision(12)
                  << "N           " << N << '\n'
                  << "Lx          " << Lx << '\n'
                  << "Ly          " << Ly << '\n'
                  << "Lz          " << Lz << '\n'
                  << "steps       " << steps << '\n'
                  << "dt          " << dt << '\n'
                  << "T           " << steps * dt << '\n'
                  << "processes   " << processes << '\n'
                  << "threads     " << threads << '\n'
                  << "mode        full\n"
                  << "time_s      " << maxima[0] << '\n'
                  << "error_final " << maxima[1] << '\n'
                  << "error_max   " << maxima[2] << '\n';
    }
    for (int d = 0; d < 3; ++d) {
        MPI_Type_free(&face[d]);
    }
    MPI_Comm_free(&comm);
    MPI_Finalize();
    return 0;
}
