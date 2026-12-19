# Lab4 — знакомство с MPI

```
Lab4/
├── Lab4.sln                     решение Visual Studio (три проекта)
├── Task1_SendRecv/main.cpp      задание 1, способ 1: MPI_Send/MPI_Recv границ + MPI_Gather
├── Task1_Allreduce/main.cpp     задание 1, способ 2: свои границы + MPI_Allreduce
└── Task2_MatVec/main.cpp        задание 2, вариант 3: матрица × вектор, ленточное разделение по столбцам
```

Задание 1 — интеграл методом средних прямоугольников, f(x) = exp(-x²) на [0; 1].
Задание 2 — столбцы матрицы рассылаются MPI_Send/MPI_Recv с производным типом,
части вектора — MPI_Scatter с производным типом, результат — MPI_Allreduce у всех процессов.

## Сборка

Нужен Microsoft MPI: среда выполнения `msmpisetup.exe` и SDK `msmpisdk.msi`.
Открыть `Lab4.sln`, конфигурация **Release | x64**.

## Запуск

```
cd build\x64\Release
mpiexec -n 4 Task1_SendRecv.exe              100 000 000 шагов (по умолчанию)
mpiexec -n 4 Task1_Allreduce.exe 1000000     число шагов аргументом
mpiexec -n 4 Task2_MatVec.exe 8000           случайная матрица 8000 × 8000
mpiexec -n 4 Task2_MatVec.exe 8 ones         матрица и вектор из единиц (проверка: все y[i] = N)
```

При N ≤ 10 программа задания 2 выводит матрицу, вектор и результат каждого процесса.
Если русский текст в консоли отображается неверно, выполнить `chcp 65001`.
