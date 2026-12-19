// способ 1: процесс 0 рассылает границы, потом Gather
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

double f(double x) {
    return std::exp(-x * x);
}

const double kA = 0.0;
const double kB = 1.0;

// точное значение для проверки
double exactIntegral() {
    return std::sqrt(std::acos(-1.0)) / 2.0 * (std::erf(kB) - std::erf(kA));
}

// средние прямоугольники на [a; b], n шагов
double midpoint(double a, double b, long long n) {
    const double h = (b - a) / static_cast<double>(n);
    double sum = 0.0;
    for (long long i = 0; i < n; ++i) {
        sum += f(a + (static_cast<double>(i) + 0.5) * h);
    }
    return sum * h;
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    SetConsoleOutputCP(CP_UTF8);

    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // число шагов можно передать аргументом
    long long steps = 100000000;
    if (argc > 1 && std::atoll(argv[1]) > 0)
        steps = std::atoll(argv[1]);

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();

    double bounds[2];
    long long myCount = 0;

    if (rank == 0) {
        const double h = (kB - kA) / static_cast<double>(steps);
        const long long base = steps / size;
        const long long extra = steps % size;

        // считаем границы для всех и рассылаем
        for (int p = size - 1; p >= 0; --p) {
            const long long first = p * base + (p < extra ? p : extra);
            const long long count = base + (p < extra ? 1 : 0);
            const double interval[2] = {kA + static_cast<double>(first) * h,
                                        kA + static_cast<double>(first + count) * h};
            if (p == 0) {
                bounds[0] = interval[0];
                bounds[1] = interval[1];
                myCount = count;
            } else {
                MPI_Send(interval, 2, MPI_DOUBLE, p, 0, MPI_COMM_WORLD);
                MPI_Send(&count, 1, MPI_LONG_LONG, p, 1, MPI_COMM_WORLD);
            }
        }
    } else {
        MPI_Recv(bounds, 2, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&myCount, 1, MPI_LONG_LONG, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    const double partial = midpoint(bounds[0], bounds[1], myCount);

    // собираем частичные суммы в процессе 0
    std::vector<double> partials(rank == 0 ? size : 0);
    MPI_Gather(&partial, 1, MPI_DOUBLE, partials.data(), 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double integral = 0.0;
        for (double v : partials)
            integral += v;

        const double elapsed = MPI_Wtime() - start;
        const double exact = exactIntegral();

        std::printf("Метод средних прямоугольников, MPI_Send/MPI_Recv + MPI_Gather\n");
        std::printf("f(x) = exp(-x^2) на [%g; %g], шагов: %lld\n", kA, kB, steps);
        std::printf("Процессов: %d\n", size);
        std::printf("Значение интеграла: %.15f\n", integral);
        std::printf("Точное значение:    %.15f\n", exact);
        std::printf("Погрешность:        %.3e\n", std::fabs(integral - exact));
        std::printf("Время: %.6f с\n", elapsed);
    }

    MPI_Finalize();
    return 0;
}
