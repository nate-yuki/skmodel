// СКиПОД, вариант 7. Один MPI-процесс обслуживает одну видеокарту.
#include <mpi.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "timings.h"

const int PARTS = 256;

struct Grid {
    int nx, ny, nz;
    size_t sx, sy;                 // шаги по x, y в элементах double
    double ax, ay, az, dt2;
};

__device__ size_t index3(int i, int j, int k, Grid g) {
    return i * g.sx + j * g.sy + k;
}

__global__ void initial(double *u, Grid g, const double *x,
                        const double *y, const double *z, double ct) {
    int k = 1 + blockIdx.x * blockDim.x + threadIdx.x;
    int j = 1 + blockIdx.y * blockDim.y + threadIdx.y;
    int i = 1 + blockIdx.z;
    if (j <= g.ny && k <= g.nz)
        u[index3(i,j,k,g)] = x[i] * y[j] * z[k] * ct;
}

// Одна нить вычисляет одну точку. В соседних адресах меняется k,
// поэтому CUDA x отвечает за k, CUDA y за j, CUDA z за i.
__global__ void advance(const double *prev, const double *u, double *next,
                        Grid g, bool first) {
    int k = 1 + blockIdx.x * blockDim.x + threadIdx.x;
    int j = 1 + blockIdx.y * blockDim.y + threadIdx.y;
    int i = 1 + blockIdx.z * blockDim.z + threadIdx.z;

    // p — номер в массиве процесса. q — номер внутри блока CUDA.
    size_t p = index3(i,j,k,g);
    int a = threadIdx.x, b = threadIdx.y, c = threadIdx.z;
    int row = blockDim.x;
    int plane = blockDim.x * blockDim.y;
    int q = c*plane + b*row + a;

    // Даже при N, кратном 32, слой k=N не входит в расчёт.
    extern __shared__ double tile[];
    bool active = i <= g.nx && j <= g.ny && k <= g.nz;
    if (active) tile[q] = u[p];
    __syncthreads();

    if (active) {
        double center = tile[q];
        // Соседа из своего блока берём из tile. За краем блока читаем u.
        double zm = (a > 0) ? tile[q-1] : u[p-1];
        double zp = (a+1 < row && k < g.nz) ? tile[q+1] : u[p+1];
        double ym = (b > 0) ? tile[q-row] : u[p-g.sy];
        double yp = (b+1 < (int)blockDim.y && j < g.ny) ? tile[q+row] : u[p+g.sy];
        double xm = (c > 0) ? tile[q-plane] : u[p-g.sx];
        double xp = (c+1 < (int)blockDim.z && i < g.nx) ? tile[q+plane] : u[p+g.sx];

        double lap = (xm - 2.0*center + xp) * g.ax
                   + (ym - 2.0*center + yp) * g.ay
                   + (zm - 2.0*center + zp) * g.az;
        if (first)
            next[p] = center + 0.5*g.dt2*lap;
        else
            next[p] = 2.0*center - prev[p] + g.dt2*lap;
    }
}

// У каждой нити свой максимум. Обмена значениями между нитями нет.
__global__ void line_errors(const double *u, Grid g, const double *x,
                            const double *y, const double *z, double ct,
                            double *lines) {
    int k = 1 + blockIdx.x * blockDim.x + threadIdx.x;
    int j = 1 + blockIdx.y * blockDim.y + threadIdx.y;
    if (j > g.ny || k > g.nz) return;
    double err = 0.0;
    for (int i = 1; i <= g.nx; ++i) {
        double exact = x[i] * y[j] * z[k] * ct;
        double e = fabs(u[index3(i,j,k,g)] - exact);
        if (!isfinite(e)) { err = INFINITY; break; }
        if (e > err) err = e;
    }
    lines[(j-1)*g.nz + k-1] = err;
}

__global__ void partial_max(const double *lines, int n, double *part) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    double best = 0.0;
    for (int q = id; q < n; q += gridDim.x * blockDim.x)
        if (lines[q] > best) best = lines[q];
    part[id] = best;
}

// Грань перпендикулярна оси d. sa, sb лежат в грани, sd идёт поперёк.
struct Face {
    int rows, cols;
    size_t sa, sb, sd;
};

__device__ size_t on_face(int q, Face f) {
    return (q / f.cols + 1) * f.sa + (q % f.cols + 1) * f.sb;
}

__global__ void periodic(double *u, Face f, int n) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= f.rows * f.cols) return;
    size_t p = on_face(q,f);
    u[p] = u[p + n*f.sd];
    u[p + (n+1)*f.sd] = u[p + f.sd];
}

__global__ void transfer(double *u, double *buf, Face f, int layer, bool pack) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= f.rows * f.cols) return;
    size_t p = on_face(q,f) + layer*f.sd;
    if (pack) buf[q] = u[p];
    else      u[p] = buf[q];
}

void fail(const char *message) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::fprintf(stderr, "rank %d: %s\n", rank, message);
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::exit(1);
}

void check(cudaError_t status, const char *call, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "mpi_cuda.cu:%d: %s\n", line, call);
        fail(cudaGetErrorString(status));
    }
}
#define CUDA(call) check((call), #call, __LINE__)

// Учитываем запуск, выполнение и ожидание на CPU. Все ядра синхронно
// завершены к началу измерения следующего участка.
void finish(double start, double &seconds) {
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    seconds += wall() - start;
}

void select_gpu(int rank) {
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int local, count, visible;
    MPI_Comm_rank(node, &local);
    MPI_Comm_size(node, &count);
    CUDA(cudaGetDeviceCount(&visible));
    // LSF может показывать каждому рангу только его собственную карту.
    int dev = (visible == 1) ? 0 : local;
    if (dev >= visible) fail("Not enough visible GPUs on this node");
    char pci[32] = {};
    CUDA(cudaDeviceGetPCIBusId(pci, sizeof pci, dev));
    std::vector<char> ids(count * sizeof pci);
    MPI_Allgather(pci, sizeof pci, MPI_CHAR, ids.data(), sizeof pci, MPI_CHAR, node);
    for (int r = 0; r < local; ++r)
        if (std::strcmp(pci, ids.data() + r*sizeof pci) == 0)
            fail("Two local MPI ranks selected the same GPU. Check LSF allocation.");
    CUDA(cudaSetDevice(dev));
    std::fprintf(stderr, "rank=%d local=%d device=%d pci=%s\n", rank, local, dev, pci);
    MPI_Comm_free(&node);
}

double *allocate(size_t count) {
    double *p;
    CUDA(cudaMalloc((void**)&p, count * sizeof(double)));
    return p;
}

double *to_gpu(const std::vector<double> &v, double &seconds) {
    double *p = allocate(v.size());
    double start = wall();
    CUDA(cudaMemcpy(p, v.data(), v.size()*sizeof(double), cudaMemcpyHostToDevice));
    CUDA(cudaDeviceSynchronize());
    seconds += wall() - start;
    return p;
}

struct Buffers {
    double *gpu, *send, *recv;
};

void exchange(double *u, Grid g, const int dims[3], const int minus[3],
              const int plus[3], MPI_Comm comm, Buffers buf, double *t) {
    int n[3] = {g.nx, g.ny, g.nz};
    Face faces[3] = {{g.ny, g.nz, g.sy, 1, g.sx},
                     {g.nx, g.nz, g.sx, 1, g.sy},
                     {g.nx, g.ny, g.sx, g.sy, 1}};
    for (int d = 0; d < 3; ++d) {
        Face f = faces[d];
        int count = f.rows * f.cols;
        int blocks = (count + 255) / 256;
        size_t bytes = count * sizeof(double);
        if (dims[d] == 1) {
            if (d < 2) {
                double start = wall();
                periodic<<<blocks,256>>>(u, f, n[d]);
                finish(start, t[PERIODIC]);
            }
            continue;                   // по z внешние границы остаются нулевыми
        }
        for (int side = 0; side < 2; ++side) {
            int dst = side == 0 ? minus[d] : plus[d];
            int src = side == 0 ? plus[d] : minus[d];
            int from = side == 0 ? 1 : n[d];
            int to = side == 0 ? n[d]+1 : 0;
            int tag = 2*d + side;
            double start;
            if (dst != MPI_PROC_NULL) {
                start = wall();
                transfer<<<blocks,256>>>(u, buf.gpu, f, from, true);
                finish(start, t[PACK]);
                start = wall();
                CUDA(cudaMemcpy(buf.send, buf.gpu, bytes, cudaMemcpyDeviceToHost));
                t[FACE_D2H] += wall() - start;
            }
            start = wall();
            MPI_Sendrecv(buf.send, count, MPI_DOUBLE, dst, tag,
                         buf.recv, count, MPI_DOUBLE, src, tag, comm, MPI_STATUS_IGNORE);
            t[EXCHANGE] += wall() - start;
            if (src != MPI_PROC_NULL) {
                start = wall();
                CUDA(cudaMemcpy(buf.gpu, buf.recv, bytes, cudaMemcpyHostToDevice));
                CUDA(cudaDeviceSynchronize());
                t[FACE_H2D] += wall() - start;
                start = wall();
                transfer<<<blocks,256>>>(u, buf.gpu, f, to, false);
                finish(start, t[UNPACK]);
            }
        }
    }
}

// Только для малых тестов. Копируем итоговое поле вне измеряемого цикла.
void dump_field(const char *prefix, int rank, const int start[3], Grid g, const double *u) {
    size_t size = (g.nx+2)*g.sx;
    std::vector<double> h(size);
    CUDA(cudaMemcpy(h.data(), u, size*sizeof(double), cudaMemcpyDeviceToHost));
    char name[1024];
    if (std::snprintf(name, sizeof name, "%s.%d", prefix, rank) >= (int)sizeof name)
        fail("Dump path too long");
    FILE *file = std::fopen(name, "w");
    if (!file) fail("Cannot create dump file");
    for (int i = 1; i <= g.nx; ++i)
        for (int j = 1; j <= g.ny; ++j)
            for (int k = 1; k <= g.nz; ++k)
                std::fprintf(file, "%d %d %d %.17g\n", start[0]+i-1, start[1]+j-1,
                             start[2]+k, h[i*g.sx + j*g.sy + k]);
    if (std::fclose(file) != 0) fail("Cannot finish dump file");
}

double number(const char *s) {
    char *end;
    double v = std::strtod(s, &end);
    if (end == s || *end || !std::isfinite(v) || v <= 0) fail("Expected a positive number");
    return v;
}

int integer(const char *s, int limit) {
    double v = number(s);
    if (v > limit || v != (int)v) fail("Expected an integer in range");
    return (int)v;
}

// Форма только основного ядра. Вся сетка N кратна 32, локальные
// размеры после разбиения MPI могут не делиться на размер блока.
dim3 step_block(const char *name) {
    if (!name || std::strcmp(name,"32x1x16") == 0) return dim3(32,1,16);
    if (std::strcmp(name,"32x2x8")  == 0) return dim3(32,2,8);
    if (std::strcmp(name,"32x4x4")  == 0) return dim3(32,4,4);
    if (std::strcmp(name,"32x8x2")  == 0) return dim3(32,8,2);
    if (std::strcmp(name,"32x16x1") == 0) return dim3(32,16,1);
    if (std::strcmp(name,"32x1x8")  == 0) return dim3(32,1,8);
    if (std::strcmp(name,"32x2x4")  == 0) return dim3(32,2,4);
    if (std::strcmp(name,"32x4x2")  == 0) return dim3(32,4,2);
    if (std::strcmp(name,"32x8x1")  == 0) return dim3(32,8,1);
    fail("Unknown WAVE_BLOCK. Example: WAVE_BLOCK=32x1x16");
    return dim3();
}

int main(int argc, char **argv) {
    double entry = wall();
    MPI_Init(&argc, &argv);
    double started = wall();
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    if (argc < 5 || argc > 7) fail("Usage: ./mpi_cuda N Lx Ly Lz [steps [dt]]");
    int N = integer(argv[1], 32768);
    if (N % 32 != 0) fail("N must be a positive multiple of 32");
    double Lx = number(argv[2]), Ly = number(argv[3]), Lz = number(argv[4]);
    int steps = argc >= 6 ? integer(argv[5], 1000000000) : 20;
    const char *repeat = std::getenv("WAVE_REPEAT");
    int runs = repeat ? integer(repeat, 1000000) : 1;
    const char *dump = std::getenv("WAVE_DUMP");
    if (dump && (N > 64 || runs != 1)) fail("WAVE_DUMP requires N <= 64 and one run");
    const double pi = std::acos(-1.0);
    double hx = Lx/N, hy = Ly/N, hz = Lz/N;
    Grid g;
    g.ax = 1.0/(hx*hx);
    g.ay = 1.0/(hy*hy);
    g.az = 1.0/(hz*hz);
    double sum = g.ax + g.ay + g.az;
    double dt = argc == 7 ? number(argv[6]) : 0.5/std::sqrt(sum);
    g.dt2 = dt*dt;
    if (!(g.dt2*sum > 0 && g.dt2*sum <= 1)) fail("Require 0 < dt^2*(ax+ay+az) <= 1");
    double omega = pi * std::sqrt(4.0/(Lx*Lx) + 4.0/(Ly*Ly) + 1.0/(Lz*Lz));

    int dims[3] = {0,0,0}, periods[3] = {1,1,0}, global[3] = {N,N,N-1};
    int coords[3], local[3], start[3], minus[3], plus[3];
    MPI_Comm comm;
    MPI_Dims_create(processes, 3, dims);
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &comm);
    MPI_Cart_coords(comm, rank, 3, coords);
    for (int d = 0; d < 3; ++d) {
        if (dims[d] > global[d]) fail("Too many MPI processes");
        int base = global[d] / dims[d], rest = global[d] % dims[d];
        local[d] = base + (coords[d] < rest ? 1 : 0);
        start[d] = coords[d]*base + std::min(coords[d],rest);
        MPI_Cart_shift(comm, d, 1, &minus[d], &plus[d]);
    }
    g.nx = local[0]; g.ny = local[1]; g.nz = local[2];
    g.sy = g.nz + 2;
    g.sx = (g.ny + 2)*g.sy;
    size_t size = (g.nx+2)*g.sx;
    int nlines = g.ny*g.nz;
    int maxface = processes > 1 ? std::max(nlines, g.nx*std::max(g.ny,g.nz)) : 0;
    size_t bytes = sizeof(double)*(3*size + nlines + PARTS + maxface
                                 + g.nx + g.ny + g.nz + 6);
    select_gpu(rank);
    size_t available, capacity;
    CUDA(cudaMemGetInfo(&available, &capacity));
    std::fprintf(stderr, "rank=%d need_MiB=%.1f free_MiB=%.1f total_MiB=%.1f\n",
                 rank, bytes/1048576.0, available/1048576.0, capacity/1048576.0);
    if (bytes > available) fail("Not enough GPU memory. Reduce N or use more GPUs.");

    double t[PHASES] = {};
    double stamp = wall();
    std::vector<double> sin_x(g.nx+2), sin_y(g.ny+2), sin_z(g.nz+2);
    for (int i = 1; i <= g.nx; ++i)
        sin_x[i] = std::sin(2*pi*((start[0]+i-1)*hx)/Lx + 3*pi);
    for (int j = 1; j <= g.ny; ++j)
        sin_y[j] = std::sin(2*pi*((start[1]+j-1)*hy)/Ly + 2*pi);
    for (int k = 1; k <= g.nz; ++k)
        sin_z[k] = std::sin(pi*((start[2]+k)*hz)/Lz);
    t[TABLES] = wall() - stamp;
    double *x = to_gpu(sin_x, t[TABLE_H2D]);
    double *y = to_gpu(sin_y, t[TABLE_H2D]);
    double *z = to_gpu(sin_z, t[TABLE_H2D]);
    double *prev = allocate(size), *u = allocate(size), *next = allocate(size);
    double *lines = allocate(nlines), *part = allocate(PARTS);
    double host_part[PARTS];
    Buffers buf = {};
    if (maxface) {
        buf.gpu = allocate(maxface);
        CUDA(cudaMallocHost((void**)&buf.send, maxface*sizeof(double)));
        CUDA(cudaMallocHost((void**)&buf.recv, maxface*sizeof(double)));
    }
    stamp = wall();
    CUDA(cudaMemset(prev, 0, size*sizeof(double)));
    CUDA(cudaMemset(u,    0, size*sizeof(double)));
    CUDA(cudaMemset(next, 0, size*sizeof(double)));
    CUDA(cudaDeviceSynchronize());
    t[ZERO] = wall() - stamp;

    // Сетка запуска шага. Для одной и двух карт nx = N или N/2,
    // ny = N, nz = N-1. Здесь деление по всем трём осям точное.
    dim3 block = step_block(std::getenv("WAVE_BLOCK"));
    dim3 grid(N/32, N/block.y, g.nx/block.z);
    if (processes > 2) {
        grid = dim3((g.nz+31)/32, (g.ny+block.y-1)/block.y,
                    (g.nx+block.z-1)/block.z);
    }
    size_t shared_bytes = block.x * block.y * block.z * sizeof(double);

    // Фиксируем геометрию вспомогательных ядер для честного сравнения.
    dim3 aux(32,8);
    dim3 plane((g.nz+31)/32, (g.ny+7)/8);
    dim3 full(plane.x, plane.y, g.nx);
    std::fprintf(stderr, "rank=%d block=%ux%ux%u grid=%ux%ux%u shared_B=%zu\n",
                 rank, block.x, block.y, block.z, grid.x, grid.y, grid.z, shared_bytes);
    t[SETUP] = wall() - started;
    double errors[2] = {};
    for (int run = 0; run < runs; ++run) {
        stamp = wall();
        MPI_Barrier(comm);
        t[READY] += wall() - stamp;
        double solve = wall();
        initial<<<full,aux>>>(u, g, x, y, z, std::cos(pi));
        finish(solve, t[INITIAL]);
        double last = 0.0, worst = 0.0;
        for (int step = 0; step < steps; ++step) {
            exchange(u, g, dims, minus, plus, comm, buf, t);
            stamp = wall();
            advance<<<grid,block,shared_bytes>>>(prev, u, next, g, step == 0);
            finish(stamp, t[UPDATE]);

            double ct = std::cos(omega*(step+1)*dt + pi);
            stamp = wall();
            line_errors<<<plane,aux>>>(next, g, x, y, z, ct, lines);
            finish(stamp, t[ERROR_LINES]);
            stamp = wall();
            partial_max<<<1,PARTS>>>(lines, nlines, part);
            finish(stamp, t[ERROR_REDUCE]);
            stamp = wall();
            CUDA(cudaMemcpy(host_part, part, sizeof host_part, cudaMemcpyDeviceToHost));
            t[ERROR_D2H] += wall() - stamp;
            stamp = wall();
            last = *std::max_element(host_part, host_part+PARTS);
            if (!std::isfinite(last)) fail("Non-finite solution");
            worst = std::max(worst,last);
            t[CPU_MAX] += wall() - stamp;
            std::swap(prev,u);
            std::swap(u,next);
        }
        double local_errors[2] = {last, worst};
        stamp = wall();
        MPI_Reduce(local_errors, errors, 2, MPI_DOUBLE, MPI_MAX, 0, comm);
        t[COLLECT] += wall() - stamp;
        double seconds = wall() - solve;
        t[SOLVE] += seconds;
        if (runs > 1 && rank == 0) {
            std::printf("run=%d N=%d processes=%d steps=%d\nT=%.12g error_final=%.12g\n"
                        "error_max=%.12g root_s=%.6f\n", run+1, N, processes, steps,
                        steps*dt, errors[0], errors[1], seconds);
            std::fflush(stdout);
        }
    }
    if (dump) dump_field(dump, rank, start, g, u);

    stamp = wall();
    if (maxface) {
        CUDA(cudaFreeHost(buf.send));
        CUDA(cudaFreeHost(buf.recv));
        CUDA(cudaFree(buf.gpu));
    }
    CUDA(cudaFree(prev)); CUDA(cudaFree(u)); CUDA(cudaFree(next));
    CUDA(cudaFree(x)); CUDA(cudaFree(y)); CUDA(cudaFree(z));
    CUDA(cudaFree(lines)); CUDA(cudaFree(part));
    MPI_Comm_free(&comm);
    t[RELEASE] = wall() - stamp;
    t[TOTAL] = wall() - started;
    t[H2D] = t[TABLE_H2D] + t[FACE_H2D];
    t[D2H] = t[FACE_D2H] + t[ERROR_D2H];
    double slow[PHASES];
    MPI_Reduce(t, slow, PHASES, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    double closing = wall();
    MPI_Finalize();
    double done = wall();
    if (rank == 0) {
        std::printf("mode mpi_cuda\nN %d\nLx %.17g\nLy %.17g\nLz %.17g\nsteps %d\n"
                    "dt %.17g\nT %.17g\nprocesses %d\nthreads 1\ngpus %d\nruns %d\n"
                    "dims %d,%d,%d\nerror_final %.17g\nerror_max %.17g\n",
                    N,Lx,Ly,Lz,steps,dt,steps*dt,processes,processes,runs,
                    dims[0],dims[1],dims[2],errors[0],errors[1]);
        std::printf("block %ux%ux%u\n", block.x, block.y, block.z);
        print_times(slow, started-entry, done-closing, done-entry);
    }
    return 0;
}
