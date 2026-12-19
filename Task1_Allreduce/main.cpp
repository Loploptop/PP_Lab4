// способ 2: каждый сам считает свои границы, итог через Allreduce
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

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

    // свой интервал по rank и size
    const double h = (kB - kA) / static_cast<double>(steps);
    const long long base = steps / size;
    const long long extra = steps % size;
    const long long first = rank * base + (rank < extra ? rank : extra);
    const long long count = base + (rank < extra ? 1 : 0);
    const double a = kA + static_cast<double>(first) * h;
    const double b = kA + static_cast<double>(first + count) * h;

    const double partial = midpoint(a, b, count);

    double integral = 0.0;
    MPI_Allreduce(&partial, &integral, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    const double elapsed = MPI_Wtime() - start;

    if (rank == 0) {
        const double exact = exactIntegral();
        std::printf("Метод средних прямоугольников, MPI_Allreduce\n");
        std::printf("f(x) = exp(-x^2) на [%g; %g], шагов: %lld\n", kA, kB, steps);
        std::printf("Процессов: %d\n", size);
        std::printf("Значение интеграла: %.15f\n", integral);
        std::printf("Точное значение:    %.15f\n", exact);
        std::printf("Погрешность:        %.3e\n", std::fabs(integral - exact));
        std::printf("Время: %.6f с\n", elapsed);
        std::fflush(stdout);
    }

    // показываем, что результат есть у всех
    for (int p = 0; p < size; ++p) {
        MPI_Barrier(MPI_COMM_WORLD);
        if (p == rank) {
            std::printf("Процесс %d: интеграл = %.15f\n", rank, integral);
            std::fflush(stdout);
        }
    }

    MPI_Finalize();
    return 0;
}
