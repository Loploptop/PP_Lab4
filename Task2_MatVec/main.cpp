// матрица на вектор, разделение по столбцам
// запуск: Task2_MatVec N [ones]
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <mpi.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

const int kPrintLimit = 10;  // больше - не печатаем

// строки лежат подряд, чтобы работал MPI_Type_vector
double** alloc2d(int rows, int cols) {
    double** a = new double*[rows];
    a[0] = new double[static_cast<std::size_t>(rows) * cols]();
    for (int i = 1; i < rows; ++i)
        a[i] = a[0] + static_cast<std::size_t>(i) * cols;
    return a;
}

void free2d(double** a) {
    delete[] a[0];
    delete[] a;
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    SetConsoleOutputCP(CP_UTF8);

    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int n = (argc > 1 && std::atoi(argv[1]) > 0) ? std::atoi(argv[1]) : 1000;
    const bool ones = (argc > 2 && std::strcmp(argv[2], "ones") == 0);

    // если n не делится на size, добиваем нулями
    const int k = (n + size - 1) / size;
    const int nc = k * size;

    // исходные данные только у процесса 0
    double** a = nullptr;
    std::vector<double> x;
    if (rank == 0) {
        a = alloc2d(n, nc);
        x.assign(nc, 0.0);
        std::mt19937 gen(std::random_device{}());
        std::uniform_int_distribution<int> dist(-9, 9);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                a[i][j] = ones ? 1.0 : dist(gen);
        for (int j = 0; j < n; ++j)
            x[j] = ones ? 1.0 : dist(gen);
    }

    // полоса: n строк по k чисел с шагом nc
    MPI_Datatype stripType;
    MPI_Type_vector(n, k, nc, MPI_DOUBLE, &stripType);
    MPI_Type_commit(&stripType);

    // кусок вектора из k чисел
    MPI_Datatype partType;
    MPI_Type_contiguous(k, MPI_DOUBLE, &partType);
    MPI_Type_commit(&partType);

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();

    // рассылаем полосы столбцов
    std::vector<double> localA(static_cast<std::size_t>(n) * k);
    if (rank == 0) {
        for (int p = 1; p < size; ++p)
            MPI_Send(&a[0][p * k], 1, stripType, p, 0, MPI_COMM_WORLD);
        // свою полосу - самому себе
        MPI_Sendrecv(&a[0][0], 1, stripType, 0, 0, localA.data(), n * k, MPI_DOUBLE, 0, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    } else {
        MPI_Recv(localA.data(), n * k, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    // раздаём куски вектора
    std::vector<double> localX(k);
    MPI_Scatter(x.data(), 1, partType, localX.data(), 1, partType, 0, MPI_COMM_WORLD);

    // вклад своих столбцов во все строки
    const double computeStart = MPI_Wtime();
    std::vector<double> partial(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        const double* row = &localA[static_cast<std::size_t>(i) * k];
        for (int j = 0; j < k; ++j)
            s += row[j] * localX[j];
        partial[i] = s;
    }
    const double computeTime = MPI_Wtime() - computeStart;

    // складываем вклады, результат у всех
    std::vector<double> y(n);
    MPI_Allreduce(partial.data(), y.data(), n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    const double elapsed = MPI_Wtime() - start;

    double maxCompute = 0.0;
    MPI_Reduce(&computeTime, &maxCompute, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // для единиц все y[i] должны быть равны n
    int ok = 1;
    if (ones)
        for (int i = 0; i < n; ++i)
            if (y[i] != n)
                ok = 0;
    int allOk = 0;
    MPI_Reduce(&ok, &allOk, 1, MPI_INT, MPI_LAND, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::printf("Умножение матрицы на вектор, ленточное разделение по столбцам\n");
        std::printf("Размерность: %d, данные: %s\n", n, ones ? "единицы" : "случайные");
        std::printf("Процессов: %d, столбцов на процесс: %d\n", size, k);
        if (n <= kPrintLimit) {
            std::printf("Матрица A:\n");
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j)
                    std::printf("%5.0f", a[i][j]);
                std::printf("\n");
            }
            std::printf("Вектор x:\n");
            for (int j = 0; j < n; ++j)
                std::printf("%5.0f", x[j]);
            std::printf("\n");
        }
        if (ones)
            std::printf("Проверка (все элементы результата равны %d): %s\n", n,
                        allOk ? "верно" : "ОШИБКА");
        std::printf("Время: %.6f с (из них умножение: %.6f с)\n", elapsed, maxCompute);
        std::fflush(stdout);
    }

    // для маленьких n каждый процесс печатает свой y
    if (n <= kPrintLimit) {
        for (int p = 0; p < size; ++p) {
            MPI_Barrier(MPI_COMM_WORLD);
            if (p == rank) {
                std::printf("Процесс %d: y =", rank);
                for (int i = 0; i < n; ++i)
                    std::printf("%6.0f", y[i]);
                std::printf("\n");
                std::fflush(stdout);
            }
        }
    }

    MPI_Type_free(&stripType);
    MPI_Type_free(&partType);
    if (a != nullptr)
        free2d(a);

    MPI_Finalize();
    return 0;
}
