#include "qr_solver.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <vector>

namespace {

// @brief считает коэффициенты вращения, обнуляющего нижний элемент пары
// @param i первая строка пары
// @param j вторая строка пары
// @param upper верхний элемент пары
// @param lower нижний элемент пары
// @return вращение с посчитанными косинусом и синусом
GivensRot MakeRotation(size_t i, size_t j, double upper, double lower) {
    GivensRot rot;
    rot.row_i = i;
    rot.row_j = j;

    const double length = std::hypot(upper, lower);
    if (length < EPS_ZERO) {
        return rot; // поворачивать нечего, остается единичное вращение
    }

    rot.c = upper / length;
    rot.s = lower / length;
    return rot;
}

// @brief ищет максимум модуля среди элементов ниже главной диагонали
// @param mat квадратная матрица
// @return max по i > j от |a_ij|
double MaxSubdiagonal(const Matrix& mat) {
    double result = 0.0;
    const size_t n = mat.GetRows();
    for (size_t i = 1; i < n; ++i) {
        for (size_t j = 0; j < i; ++j) {
            const double value = std::abs(mat(i, j));
            if (value > result) {
                result = value;
            }
        }
    }
    return result;
}

// @brief пишет шапку и строки таблицы точности в csv
// @param out поток файла
// @param mode название режима работы алгоритма
// @param stats статистика по собственным парам
void WriteAccuracyRows(std::ofstream& out, const std::string& mode, const std::vector<EigenPairStats>& stats) {
    for (size_t i = 0; i != stats.size(); ++i) {
        out << mode << "," << i << ","
            << stats[i].lambda_exact << ","
            << stats[i].lambda_found << ","
            << stats[i].eval_error << ","
            << stats[i].evec_residual << "\n";
    }
}

// @brief пишет историю сходимости в csv
// @param out поток файла
// @param mode название режима работы алгоритма
// @param history значения max поддиагонального элемента по итерациям
void WriteConvergenceRows(std::ofstream& out, const std::string& mode, const std::vector<double>& history) {
    for (size_t k = 0; k != history.size(); ++k) {
        out << mode << "," << k << "," << history[k] << "\n";
    }
}

} // namespace

void ApplyGivensLeft(Matrix& mat, const GivensRot& rot, size_t col_start) {
    const size_t cols = mat.GetCols();
    for (size_t j = col_start; j < cols; ++j) { // col_start для оптимизации т.к. все что левее col уже 0
        const double upper = mat(rot.row_i, j);
        const double lower = mat(rot.row_j, j);

        mat(rot.row_i, j) = rot.c * upper + rot.s * lower;
        mat(rot.row_j, j) = -rot.s * upper + rot.c * lower;
    }
}

void ApplyGivensRight(Matrix& mat, const GivensRot& rot, size_t row_end) {
    const size_t limit = mat.GetRows() < row_end ? mat.GetRows() : row_end;
    for (size_t i = 0; i < limit; ++i) {
        const double left = mat(i, rot.row_i);
        const double right = mat(i, rot.row_j);

        mat(i, rot.row_i) = rot.c * left + rot.s * right;
        mat(i, rot.row_j) = -rot.s * left + rot.c * right;
    }
}

Matrix ReduceToHessenberg(const Matrix& src, Matrix& q_accum) {
    Matrix h = src;
    const size_t n = h.GetRows();

    // на каждом столбце обнуляем элементы начиная с третьей строки
    for (size_t col = 0; col + 2 < n; ++col) {
        const size_t pivot_row = col + 1; // строка с ненулевым элементом, который не трогаем

        for (size_t row = col + 2; row < n; ++row) {
            const double upper = h(pivot_row, col);
            const double lower = h(row, col);

            if (std::abs(upper) < EPS_ZERO && std::abs(lower) < EPS_ZERO) {
                continue; // обнулять нечего
            }

            const GivensRot rot = MakeRotation(pivot_row, row, upper, lower);

            // умножение слева затрагивает только строки pivot_row и row
            ApplyGivensLeft(h, rot, col);
            // умножение справа затрагивает только столбцы pivot_row и row
            ApplyGivensRight(h, rot, n);
            // то же вращение накапливаем в матрице преобразования
            ApplyGivensRight(q_accum, rot, n);
        }
    }
    return h;
}

void PerformQrIteration(Matrix& mat_a, Matrix& mat_q, bool is_hessenberg) {
    const size_t n = mat_a.GetRows();
    std::vector<GivensRot> rotations;
    rotations.reserve(n);

    // прямой ход: вращениями слева обнуляем поддиагональные элементы, получаем R
    for (size_t col = 0; col + 1 < n; ++col) {
        const size_t first_row = col + 1;
        const size_t last_row = is_hessenberg ? col + 1 : n - 1;

        for (size_t row = first_row; row <= last_row; ++row) {
            const double upper = mat_a(col, col); // диагональный эоемент (опорный, его не зануляем)
            const double lower = mat_a(row, col); // элемент который зануляем

            if (std::abs(upper) < EPS_ZERO && std::abs(lower) < EPS_ZERO) {
                continue; // пара уже нулевая
            }

            const GivensRot rot = MakeRotation(col, row, upper, lower);
            ApplyGivensLeft(mat_a, rot, col);
            rotations.push_back(rot);
        }
    }

    // обратный ход: те же вращения справа дают A = R Q, а mat_q накапливает СВ
    for (const GivensRot& rot : rotations) {
        ApplyGivensRight(mat_a, rot, n);
        ApplyGivensRight(mat_q, rot, n);
    }
}

QrSolverResult SolveQrEigen(const Matrix& src, bool use_hessenberg, double eps_stop, size_t max_iters) {
    QrSolverResult result;
    const size_t n = src.GetRows();

    Matrix mat_a = src;
    Matrix mat_q = CreateIdentity(n); // Q, в ней накапливаются ВСЕ преобразования от A->H до H->R
    // (в функциях которые реализуют вращения, тоже передается Q по ссылке чтобы мы могли ее менять)
    // в итоге A = QAkQ^T (т.е. типо Q Lambda Q^T)

    const auto start = std::chrono::steady_clock::now();

    if (use_hessenberg) {
        mat_a = ReduceToHessenberg(mat_a, mat_q); // Q передается по ссылке чтобы ее можно было менять
    }

    double current = MaxSubdiagonal(mat_a);
    result.convergence_history.push_back(current);

    while (result.iterations < max_iters && current >= eps_stop) {
        PerformQrIteration(mat_a, mat_q, use_hessenberg); // Q передается по ссылке тоже
        ++result.iterations;

        current = MaxSubdiagonal(mat_a);
        result.convergence_history.push_back(current);
    }

    const auto finish = std::chrono::steady_clock::now();
    result.time_ms = std::chrono::duration<double, std::milli>(finish - start).count();

    result.eigenvalues.resize(n);
    for (size_t i = 0; i != n; ++i) {
        result.eigenvalues[i] = mat_a(i, i); // СЧ должны лежать на гл диаг после всех итераций
    }

    result.eigenvectors = mat_q; // столбцы матрицы Q = СВ матрицы A
    return result;
}

void EvaluateAccuracy(const Matrix& orig_a, const std::vector<double>& exact_evals, QrSolverResult& res) {
    const size_t n = res.eigenvalues.size();

    // сортируем индексы по возрастанию найденных СЧ, чтобы не потерять привязку к столбцам СВ
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t{0}); // заполняем 0..n-1
    std::sort(order.begin(), order.end(), [&res](size_t left, size_t right) {
        return res.eigenvalues[left] < res.eigenvalues[right];
    });

    // синхронно переставляем СЧ и соответствующие столбцы СВ по отсортированным индексам
    std::vector<double> sorted_evals(n, 0.0);
    Matrix sorted_vecs(n, n);
    for (size_t i = 0; i != n; ++i) {
        sorted_evals[i] = res.eigenvalues[order[i]];
        for (size_t row = 0; row != n; ++row) {
            sorted_vecs(row, i) = res.eigenvectors(row, order[i]);
        }
    }

    // сортируем эталонные СЧ по возрастанию для сопоставления с найденными
    std::vector<double> sorted_exact = exact_evals;
    std::sort(sorted_exact.begin(), sorted_exact.end());

    res.eigenvalues = sorted_evals;
    res.eigenvectors = sorted_vecs;
    res.stats.assign(n, EigenPairStats{});

    const size_t pairs = sorted_exact.size() < n ? sorted_exact.size() : n;
    for (size_t i = 0; i != n; ++i) {
        // абсолютная ошибка собственного числа
        res.stats[i].lambda_found = sorted_evals[i];
        res.stats[i].lambda_exact = (i < pairs) ? sorted_exact[i] : 0.0;
        res.stats[i].eval_error = std::abs(sorted_evals[i] - res.stats[i].lambda_exact);

        // вытаскиваем i-й собственный вектор из столбца матрицы
        std::vector<double> vec(n, 0.0);
        for (size_t row = 0; row != n; ++row) {
            vec[row] = sorted_vecs(row, i);
        }

        // невязка r_i = A * v_i - lambda_i * v_i считается по исходной матрице, а не по приведенной
        const std::vector<double> a_vec = orig_a.MultiplyVector(vec);
        std::vector<double> residual(n, 0.0);
        for (size_t row = 0; row != n; ++row) {
            residual[row] = a_vec[row] - sorted_evals[i] * vec[row];
        }

        // относительная норма невязки ro_i = ||r_i||_2 / ||v_i||_2 (апостериорная оценка точности)
        const double vec_norm = VecNorm2(vec);
        res.stats[i].evec_residual = (vec_norm < EPS_ZERO) ? 0.0 : VecNorm2(residual) / vec_norm;
    }
}


void RunExperiment1(ExperimentConfig& cfg) {
    std::cout << "experiment 1 started\n";

    constexpr size_t DIM = 10;          // размерность матрицы
    constexpr double EPS_STOP = 1e-12;  // требуемая точность

    std::vector<double> exact(DIM, 0.0);
    for (size_t i = 0; i != DIM; ++i) {
        exact[i] = static_cast<double>(i + 1);
    }

    const Matrix matrix_a = CreateSymmetricEigen(exact, cfg.gen);

    QrSolverResult direct = SolveQrEigen(matrix_a, false, EPS_STOP, QR_MAX_ITERS);
    EvaluateAccuracy(matrix_a, exact, direct);

    QrSolverResult hessenberg = SolveQrEigen(matrix_a, true, EPS_STOP, QR_MAX_ITERS);
    EvaluateAccuracy(matrix_a, exact, hessenberg);

    // точность по каждому СЧ и каждому СВ
    std::ofstream accuracy(cfg.csv_dir + "/exp1_accuracy.csv");
    accuracy << std::setprecision(17);
    accuracy << "mode,index,lambda_exact,lambda_found,eval_error,evec_residual\n";
    WriteAccuracyRows(accuracy, "Direct", direct.stats);
    WriteAccuracyRows(accuracy, "Hessenberg", hessenberg.stats);
    accuracy.close();

    // история убывания максимального внедиагонального элемента
    std::ofstream convergence(cfg.csv_dir + "/exp1_convergence.csv");
    convergence << std::setprecision(17);
    convergence << "mode,iteration,max_offdiag\n";
    WriteConvergenceRows(convergence, "Direct", direct.convergence_history);
    WriteConvergenceRows(convergence, "Hessenberg", hessenberg.convergence_history);
    convergence.close();

    std::cout << "direct: iterations = " << direct.iterations
              << ", time = " << direct.time_ms << " ms\n";
    std::cout << "hessenberg: iterations = " << hessenberg.iterations
              << ", time = " << hessenberg.time_ms << " ms\n";
    std::cout << "experiment 1 completed\n";
}

void RunExperiment2(ExperimentConfig& cfg) {
    std::cout << "experiment 2 started\n";

    constexpr double EPS_STOP = 1e-10;  // требуемая точность
    const std::vector<double> deltas = {2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01};

    std::ofstream out(cfg.csv_dir + "/exp2_separation.csv");
    out << std::setprecision(17);
    out << "delta,ratio,iters_direct,iters_hessenberg,time_direct_ms,time_hessenberg_ms,max_error\n";

    for (const double delta : deltas) {
        // два старших СЧ сближаются по мере уменьшения delta
        const std::vector<double> exact = {10.0, 10.0 - delta, 6.0, 4.0, 2.0, 1.0};
        const Matrix matrix_a = CreateSymmetricEigen(exact, cfg.gen);

        QrSolverResult direct = SolveQrEigen(matrix_a, false, EPS_STOP, QR_MAX_ITERS);
        EvaluateAccuracy(matrix_a, exact, direct);

        QrSolverResult hessenberg = SolveQrEigen(matrix_a, true, EPS_STOP, QR_MAX_ITERS);
        EvaluateAccuracy(matrix_a, exact, hessenberg);

        // отношение двух старших по модулю СЧ задает скорость сходимости
        const double ratio = (10.0 - delta) / 10.0;

        double max_error = 0.0;
        for (const EigenPairStats& pair : direct.stats) {
            max_error = std::max(max_error, pair.eval_error);
        }
        for (const EigenPairStats& pair : hessenberg.stats) {
            max_error = std::max(max_error, pair.eval_error);
        }

        out << delta << "," << ratio << ","
            << direct.iterations << "," << hessenberg.iterations << ","
            << direct.time_ms << "," << hessenberg.time_ms << ","
            << max_error << "\n";

        std::cout << "delta = " << delta << ": direct = " << direct.iterations
                  << " iters, hessenberg = " << hessenberg.iterations << " iters\n";
    }

    out.close();
    std::cout << "experiment 2 completed\n";
}

void RunExperiment3(ExperimentConfig& cfg) {
    std::cout << "experiment 3 started\n";

    constexpr double EPS_STOP = 1e-12; // требуемая точность
    const std::vector<size_t> dimensions = {5, 8, 10, 12, 15, 18, 20, 25};

    std::ofstream out(cfg.csv_dir + "/exp3_timing.csv");
    out << std::setprecision(17);
    out << "n,time_direct_ms,time_hessenberg_ms\n";

    for (const size_t n : dimensions) {
        std::vector<double> exact(n, 0.0);
        for (size_t i = 0; i != n; ++i) {
            exact[i] = static_cast<double>(i + 1);
        }

        const Matrix matrix_a = CreateSymmetricEigen(exact, cfg.gen);

        const QrSolverResult direct = SolveQrEigen(matrix_a, false, EPS_STOP, QR_MAX_ITERS);
        const QrSolverResult hessenberg = SolveQrEigen(matrix_a, true, EPS_STOP, QR_MAX_ITERS);

        out << n << "," << direct.time_ms << "," << hessenberg.time_ms << "\n";

        std::cout << "n = " << n << ": direct = " << direct.time_ms
                  << " ms, hessenberg = " << hessenberg.time_ms << " ms\n";
    }

    out.close();
    std::cout << "experiment 3 completed\n";
}

void ExportAnimationData(ExperimentConfig& cfg) {
    constexpr size_t DIM = 10;
    constexpr double EPS_STOP = 1e-12;
    std::vector<double> exact(DIM);
    for (size_t i = 0; i != DIM; ++i) exact[i] = double(i + 1);
    const Matrix src = CreateSymmetricEigen(exact, cfg.gen);

    auto dump = [&](bool hess, const std::string& path) {
        std::ofstream out(path);
        out << std::setprecision(10);
        Matrix mat_a = src, mat_q = CreateIdentity(DIM);
        if (hess) mat_a = ReduceToHessenberg(mat_a, mat_q);
        auto save = [&](size_t it) {
            for (size_t i = 0; i != DIM; ++i)
                for (size_t j = 0; j != DIM; ++j)
                    out << it << "," << i << "," << j << "," << std::abs(mat_a(i, j)) << "\n";
        };
        size_t it = 0;
        double cur = MaxSubdiagonal(mat_a);
        save(it);
        while (it != QR_MAX_ITERS && !(cur < EPS_STOP)) {
            PerformQrIteration(mat_a, mat_q, hess);
            save(++it);
            cur = MaxSubdiagonal(mat_a);
        }
    };
    dump(false, cfg.csv_dir + "/anim_direct.csv");
    dump(true, cfg.csv_dir + "/anim_hessenberg.csv");
}
