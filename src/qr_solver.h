#pragma once

#include "lab7_matrix.h"

#include <cstddef>
#include <random>
#include <string>
#include <vector>

// предельное число итераций QR-алгоритма
inline constexpr size_t QR_MAX_ITERS = 200000;

// одно плоское вращение Гивенса, действующее на две строки или два столбца
struct GivensRot {
    size_t row_i = 0; // первая затрагиваемая строка
    size_t row_j = 0; // вторая затрагиваемая строка
    double c = 1.0;   // косинус угла поворота
    double s = 0.0;   // синус угла поворота
};

// статистика по одной собственной паре
struct EigenPairStats {
    double lambda_exact = 0.0;   // эталонное СЧ
    double lambda_found = 0.0;   // найденное СЧ
    double eval_error = 0.0;     // абсолютная ошибка СЧ
    double evec_residual = 0.0;  // относительная норма невязки СВ
};

// полный результат работы QR-алгоритма
struct QrSolverResult {
    std::vector<double> eigenvalues; // найденные СЧ
    Matrix eigenvectors;             // СВ по столбцам
    size_t iterations = 0;           // число выполненных итераций
    double time_ms = 0.0;            // время работы в миллисекундах
    std::vector<double> convergence_history; // max внедиагональный элемент по итерациям
    std::vector<EigenPairStats> stats;       // точность по каждой паре
};

// параметры запуска экспериментов
struct ExperimentConfig {
    std::mt19937 gen;                 // генератор случайных чисел
    std::string csv_dir = "../csv";   // папка с csv-файлами результатов
};

// @brief применяет вращение слева, то есть меняет только две строки матрицы
// @param mat матрица, которую меняем на месте
// @param rot вращение
// @param col_start первый затрагиваемый столбец
void ApplyGivensLeft(Matrix& mat, const GivensRot& rot, size_t col_start);

// @brief применяет вращение справа, то есть меняет только два столбца матрицы
// @param mat матрица, которую меняем на месте
// @param rot вращение
// @param row_end граница строк, строки от 0 до row_end - 1 включительно
void ApplyGivensRight(Matrix& mat, const GivensRot& rot, size_t row_end);

// @brief приводит матрицу к верхней форме Хессенберга и накапливает матрицу преобразования
// @param src исходная квадратная матрица
// @param q_accum матрица накопления, должна быть единичной на входе, на выходе равна G из H = G^T A G
// @return матрица в форме Хессенберга
Matrix ReduceToHessenberg(const Matrix& src, Matrix& q_accum);

// @brief выполняет один шаг QR-алгоритма
// @param mat_a текущая матрица, после шага равна R Q
// @param mat_q накопленная матрица преобразований, домножается на Q справа
// @param is_hessenberg если true, при обнулении берется только одна поддиагональ
void PerformQrIteration(Matrix& mat_a, Matrix& mat_q, bool is_hessenberg);

// @brief ищет все СЧ и СВ QR-алгоритмом
// @param src исходная квадратная матрица
// @param use_hessenberg нужно ли предварительное приведение к форме Хессенберга
// @param eps_stop порог по максимуму поддиагональных элементов
// @param max_iters предельное число итераций
// @return найденные СЧ, СВ, история сходимости и время работы
QrSolverResult SolveQrEigen(const Matrix& src, bool use_hessenberg, double eps_stop, size_t max_iters);

// @brief считает покомпонентную точность найденных СЧ и СВ
// @param orig_a исходная матрица, по ней считается невязка СВ
// @param exact_evals эталонные СЧ
// @param res результат работы алгоритма, дополняется статистикой по парам
void EvaluateAccuracy(const Matrix& orig_a, const std::vector<double>& exact_evals, QrSolverResult& res);

// @brief проверяет точность по каждому СЧ и СВ и пишет историю сходимости
// @param cfg параметры запуска
void RunExperiment1(ExperimentConfig& cfg);

// @brief исследует влияние отделимости СЧ на скорость сходимости
// @param cfg параметры запуска
void RunExperiment2(ExperimentConfig& cfg);

// @brief сравнивает время работы алгоритма с Хессенбергом и без при росте размерности
// @param cfg параметры запуска
void RunExperiment3(ExperimentConfig& cfg);

void ExportAnimationData(ExperimentConfig& cfg);
