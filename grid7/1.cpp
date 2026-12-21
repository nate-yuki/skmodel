#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

std::size_t index(int i, int j, int k, int N) {
    return (static_cast<std::size_t>(i) * N + j) * (N + 1) + k;
}

double exact_sol (double sinx, double siny, double sinz, double time_factor) {
    return sinx * siny * sinz * time_factor;
}

int main(int argc, char* argv[]) {
    if (argc < 5 || argc > 7) {
        std::cerr << "Usage: " << argv[0] << " N Lx Ly Lz [steps] [dt]\n";
        return 1;
    }
    int N = std::atoi(argv[1]);
    double Lx = std::atof(argv[2]);
    double Ly = std::atof(argv[3]);
    double Lz = std::atof(argv[4]);
    int steps = (argc >= 6) ? std::atoi(argv[5]) : 20;
    if (N < 3 || steps < 1 || Lx <= 0.0 || Ly <= 0.0 || Lz <= 0.0) {
        std::cerr << "Require N >= 3, steps >= 1 and positive lengths.\n";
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
        std::cerr << "Invalid dt: require dt^2*(ax+ay+az) <= 1.\n";
        return 3;
    }
    double omega = pi * std::sqrt(4.0 / (Lx * Lx) + 4.0 / (Ly * Ly)
                                        + 1.0 / (Lz * Lz));

    std::size_t size = static_cast<std::size_t>(N) * N * (N + 1);
    std::vector<double> previous(size, 0.0), current(size, 0.0), next(size, 0.0);
    std::vector<double> sin_x(N), sin_y(N), sin_z(N + 1, 0.0);
    for (int i = 0; i < N; ++i) {
        sin_x[i] = std::sin(2.0 * pi * (i * hx) / Lx + 3.0 * pi);
        sin_y[i] = std::sin(2.0 * pi * (i * hy) / Ly + 2.0 * pi);
    }
    for (int k = 1; k < N; ++k) {
        sin_z[k] = std::sin(pi * (k * hz) / Lz);
    }

    int threads = 1;
#ifdef _OPENMP
    omp_set_dynamic(0);
#pragma omp parallel
    {
#pragma omp single
        threads = omp_get_num_threads();
    }
#endif
    auto started = std::chrono::steady_clock::now();

#ifdef _OPENMP
#pragma omp parallel for collapse(2)
#endif
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            for (int k = 1; k < N; ++k) {
                current[index(i, j, k, N)] = sin_x[i] * sin_y[j] * sin_z[k]
                                            * std::cos(pi);
            }
        }
    }

    double final_error = 0.0, maximum_error = 0.0;
    for (int step = 0; step < steps; ++step) {
        double time_factor = std::cos(omega * (step + 1) * dt + pi);
        final_error = 0.0;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) reduction(max:final_error)
#endif
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                int im = (i == 0) ? N - 1 : i - 1;
                int ip = (i == N - 1) ? 0 : i + 1;
                int jm = (j == 0) ? N - 1 : j - 1;
                int jp = (j == N - 1) ? 0 : j + 1;
                for (int k = 1; k < N; ++k) {
                    std::size_t p = index(i, j, k, N);
                    double laplace =
                        (current[index(im, j, k, N)] - 2.0 * current[p]
                         + current[index(ip, j, k, N)]) * ax
                        + (current[index(i, jm, k, N)] - 2.0 * current[p]
                           + current[index(i, jp, k, N)]) * ay
                        + (current[p - 1] - 2.0 * current[p] + current[p + 1]) * az;
                    if (step == 0) {
                        next[p] = current[p] + 0.5 * dt * dt * laplace;
                    } else {
                        next[p] = 2.0 * current[p] - previous[p] + dt * dt * laplace;
                    }
                    double exact = exact_sol(sin_x[i], sin_y[j], sin_z[k], time_factor);
                    final_error = std::max(final_error, std::abs(next[p] - exact));
                }
            }
        }
        maximum_error = std::max(maximum_error, final_error);
        previous.swap(current);
        current.swap(next);
    }
    double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();

    std::cout << std::setprecision(12)
              << "N           " << N << '\n'
              << "Lx          " << Lx << '\n'
              << "Ly          " << Ly << '\n'
              << "Lz          " << Lz << '\n'
              << "steps       " << steps << '\n'
              << "dt          " << dt << '\n'
              << "T           " << steps * dt << '\n'
              << "threads     " << threads << '\n'
              << "time_s      " << seconds << '\n'
              << "error_final " << final_error << '\n'
              << "error_max   " << maximum_error << '\n';
    return 0;
}
