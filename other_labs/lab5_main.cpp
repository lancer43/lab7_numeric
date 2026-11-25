#include "matrix.h"

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <random>
#include <iomanip>

// набор параметров для запуска экспериментов
struct ExperimentConfig {
    std::mt19937 gen;                    // генератор случайных чисел
    std::string csv_dir = "../csv";      // папка с csv-файлами результатов
};

// результат одной итерации экспериментов 1 и 2 (поиск СЧ через характеристический полином)
struct EigenResult {
    size_t n;                            // размерность матрицы
    double time_ms;                      // время метода Хессенберга в миллисекундах
    std::vector<double> eigenvalues;     // эталонные собственные числа
    std::vector<double> poly_coeffs;     // коэффициенты характеристического полинома от старшей степени к младшей
};

// результат одной итерации эксперимента 3 (возмущение матрицы)
struct PerturbResult {
    double eps;                          // относительный уровень возмущения по норме Фробениуса
    std::vector<double> eigenvalues;     // эталонные собственные числа базовой матрицы
    std::vector<double> poly_coeffs;     // коэффициенты полинома возмущенной матрицы
};

constexpr double EPS_ZERO = 1e-15; // порог, ниже которого элемент считается нулем

// приведение матрицы к верхней форме Хессенберга вращениями Гивенса
/*
    для каждого столбца col обнуляем элементы ниже первой поддиагонали (строки row от col+2 до n-1),
    каждое вращение действует на строки и столбцы row-1 и row (преобразование подобия T^T * A * T);
    если оба элемента для cos и sin равны нулю, вращение пропускаем чтобы не делить на ноль
*/
inline Matrix ReduceToHessenberg(const Matrix& src) {
    Matrix H = src;
    const size_t n = H.GetRows();

    for (size_t col = 0; col + 2 < n; ++col) {
        const size_t pivot_row = col + 1; // индекс первой поддиагонали (i в лекции)

        for (size_t row = col + 2; row < n; ++row) {
            const double a_diag = H(pivot_row, col);
            const double a_below = H(row, col);

            if (std::abs(a_diag) < EPS_ZERO && std::abs(a_below) < EPS_ZERO) {
                continue;
            }

            const double r = std::hypot(a_diag, a_below);
            const double c = a_diag / r; // cos
            const double s = a_below / r; // sin

            // применяем вращение слева: строки pivot_row и row
            for (size_t j = col; j < n; ++j) {
                const double temp_up = c * H(pivot_row, j) + s * H(row, j);
                const double temp_low = -s * H(pivot_row, j) + c * H(row, j);
                H(pivot_row, j) = temp_up;
                H(row, j) = temp_low;
            }

            // применяем вращение справа: столбцы pivot_row и row
            for (size_t i = 0; i < n; ++i) {
                const double temp_left = c * H(i, pivot_row) + s * H(i, row);
                const double temp_right = -s * H(i, pivot_row) + c * H(i, row);
                H(i, pivot_row) = temp_left;
                H(i, row) = temp_right;
            }
        }
    }

    return H;
}


// коэффициенты характеристического полинома det(H - lambda * E) матрицы Хессенберга
/*
    рекуррента разложения по последнему столбцу (нумерация m от 1 до n):
    D_0 = 1
    D_m = (h_mm - lambda) * D_{m-1} + sum_{j=1}^{m-1} (-1)^{m-j} * h_{j,m} * (k_m * ... * k_{j+1}) * D_{j-1},
    где k_i = h_{i,i-1}. полиномы храним векторами коэффициентов от младшей степени к старшей,
    в конце разворачиваем старшую степень вперед (порядок для numpy.roots)
*/
inline std::vector<double> CharacteristicPoly(const Matrix& H) {
    const size_t n = H.GetRows();

    // список полиномов D_0 .. D_n, каждый хранится от младшей степени к старшей
    std::vector<std::vector<double>> d_list(n + 1);
    d_list[0] = {1.0};

    for (size_t m = 1; m <= n; ++m) {
        // множитель (h_mm - lambda) при D_{m-1}: часть про коэффициенту кладем в текущую степень,
        // часть с -lambda сдвигает полином на одну степень вверх
        std::vector<double> cur(m + 1, 0.0);
        const double diag_elem = H(m - 1, m - 1); // элемент диагонали h_mm
        for (size_t p = 0; p < d_list[m - 1].size(); ++p) {
            cur[p] += diag_elem * d_list[m - 1][p];   // часть h_mm * D_{m-1}
            cur[p + 1] -= d_list[m - 1][p];      // часть -lambda * D_{m-1}
        }

        // сумма по j: произведение k_m * ... * k_{j+1} накапливаем снизу вверх
        double prod_k = 1.0;
        for (size_t j = m - 1; j >= 1; --j) {
            prod_k *= H(j, j - 1); // добавляем k_{j+1} = h_{j+1,j} (в 0-индексации H(j, j-1))
            if (prod_k == 0.0) {
                break; // дальнейшие слагаемые тоже обнуляются
            }
            const double sign = ((m - j) % 2 == 0) ? 1.0 : -1.0;
            const double coef = sign * H(j - 1, m - 1) * prod_k; // h_{j,m} в 0-индексации
            const auto& prev = d_list[j - 1];
            for (size_t p = 0; p < prev.size(); ++p) {
                cur[p] += coef * prev[p];
            }
        }

        d_list[m] = cur;
    }

    std::vector<double> coeffs = d_list[n];
    std::reverse(coeffs.begin(), coeffs.end()); // старшая степень вперед, как ожидает numpy.roots
    return coeffs;
}

// запись массива результатов экспериментов 1 и 2 в csv
inline void SaveEigenResultsToCSV(const std::vector<EigenResult>& data, const std::string& filename) {
    std::ofstream csv(filename);
    csv << std::setprecision(17);
    csv << "n,time_ms,eigenvalues,poly_coeffs\n";

    for (const auto& el : data) {
        csv << el.n << "," << el.time_ms << ",";
        for (size_t i = 0; i != el.eigenvalues.size(); ++i) {
            csv << el.eigenvalues[i] << (i + 1 == el.eigenvalues.size() ? "" : ";");
        }
        csv << ",";
        for (size_t i = 0; i != el.poly_coeffs.size(); ++i) {
            csv << el.poly_coeffs[i] << (i + 1 == el.poly_coeffs.size() ? "" : ";");
        }
        csv << "\n";
    }
}

// запись массива результатов эксперимента 3 в csv
inline void SavePerturbResultsToCSV(const std::vector<PerturbResult>& data, const std::string& filename) {
    std::ofstream csv(filename);
    csv << std::setprecision(17);
    csv << "eps,eigenvalues,poly_coeffs\n";

    for (const auto& el : data) {
        csv << el.eps << ",";
        for (size_t i = 0; i != el.eigenvalues.size(); ++i) {
            csv << el.eigenvalues[i] << (i + 1 == el.eigenvalues.size() ? "" : ";");
        }
        csv << ",";
        for (size_t i = 0; i != el.poly_coeffs.size(); ++i) {
            csv << el.poly_coeffs[i] << (i + 1 == el.poly_coeffs.size() ? "" : ";");
        }
        csv << "\n";
    }
}

// эксперименты 1 и 2: точность и время метода Хессенберга + характеристического полинома
/*
    сетка размерностей комбинированная: мелкий шаг 10,12,...,24 для графика ошибки
    (выше 24 корни полинома начинают сильно искажаться), крупный шаг 50..300 для графика времени;
    замеряется только время ReduceToHessenberg
*/
inline void RunExperiment1And2(ExperimentConfig& cfg) {
    std::cout << "Experiment 1 and 2 started\n";

    std::vector<size_t> dimensions = {10, 12, 14, 16, 18, 20, 22, 24,
                                      50, 100, 150, 200, 250, 300};
    std::vector<EigenResult> results;

    for (const size_t n : dimensions) {
        // эталонные собственные числа 1, 2, ..., n
        std::vector<double> eigenvalues(n);
        for (size_t i = 0; i != n; ++i) {
            eigenvalues[i] = static_cast<double>(i + 1);
        }

        const Matrix A = CreateSymmetricEigen(eigenvalues, cfg.gen);

        // замеряем только приведение к форме Хессенберга
        const auto start = std::chrono::high_resolution_clock::now();
        const Matrix H = ReduceToHessenberg(A);
        if (n == 10) {
            std::cout << "H(2, 0) = " << H(2, 0) << ", H(3, 0) = " << H(3, 0) << "\n";
        }

        const auto finish = std::chrono::high_resolution_clock::now();
        const double time_ms = std::chrono::duration<double, std::milli>(finish - start).count();

        EigenResult res;
        res.n = n;
        res.time_ms = time_ms;
        res.eigenvalues = eigenvalues;
        res.poly_coeffs = CharacteristicPoly(H);
        results.push_back(res);
    }

    SaveEigenResultsToCSV(results, cfg.csv_dir + "/exp12_hessenberg.csv");
    std::cout << "Experiment 1 and 2 completed successfully\n";
}

// эксперимент 3: устойчивость СЧ к возмущению матрицы
/*
    базовая матрица n = 10 с СЧ 1..10; для eps от 0.01 до 0.10 добавляем
    симметризованный случайный шум deltaA с ||deltaA||_F = eps * ||A||_F,
    затем считаем форму Хессенберга и коэффициенты полинома
*/
inline void RunExperiment3(ExperimentConfig& cfg) {
    std::cout << "Experiment 3 started\n";

    constexpr size_t BASE_N = 10; // размерность базовой матрицы
    std::vector<double> eigenvalues(BASE_N);
    for (size_t i = 0; i != BASE_N; ++i) {
        eigenvalues[i] = static_cast<double>(i + 1);
    }

    const Matrix A = CreateSymmetricEigen(eigenvalues, cfg.gen);
    const double norm_a = A.NormFrobenius();

    std::uniform_real_distribution<double> dis(-1.0, 1.0);
    std::vector<PerturbResult> results;

    for (int e = 1; e <= 10; ++e) {
        const double eps = e * 0.01; // уровень относительного возмущения

        // случайный шум и его симметризация E_sym = 0.5 * (E + E^T)
        Matrix noise(BASE_N, BASE_N);
        for (size_t i = 0; i != BASE_N; ++i) {
            for (size_t j = 0; j != BASE_N; ++j) {
                noise(i, j) = dis(cfg.gen);
            }
        }
        const Matrix noise_sym = (noise + noise.Transpose()) * 0.5;

        // нормируем так чтобы ||deltaA||_F = eps * ||A||_F
        const Matrix delta_a = noise_sym * (eps * norm_a / noise_sym.NormFrobenius());
        const Matrix A_pert = A + delta_a;

        const Matrix H = ReduceToHessenberg(A_pert);

        PerturbResult res;
        res.eps = eps;
        res.eigenvalues = eigenvalues;
        res.poly_coeffs = CharacteristicPoly(H);
        results.push_back(res);
    }

    SavePerturbResultsToCSV(results, cfg.csv_dir + "/exp3_perturbation.csv");
    std::cout << "Experiment 3 completed successfully\n";
}

int main() {
    ExperimentConfig cfg;
    cfg.gen.seed(42);

    RunExperiment1And2(cfg);
    RunExperiment3(cfg);

    std::cout << "all experiments completed\n";
    return 0;
}
