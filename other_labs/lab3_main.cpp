#include "matrix_class.h"

#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>
#include <string>
#include <random>

struct Data {
    std::string type;       // вспомогательное поле с названием типа матрицы (диагональная, с хорошим ч.обус., гильберта)
    double cond_A;          // число обусловленности
    double rel_per;         // относительная норма возмущения
    double delta_b_norm;    // норма возмущения
    double rel_err;         // относительная погрешность
    double abs_err;         // абсолютная погрешность
    double rel_discrep;     // относительная норма невязки
    size_t n;               // размерность исследуемой матрицы
};

struct TimeData {
    size_t n;               // размерность исследуемой матрицы
    double time_ms;         // время вычисления методом
};

struct MatrixWithWorstDir {
    Matrix<double> A;
    std::vector<double> worst_direction; // собственный вектор для минимального собственного числа
};

// создание диагональной матрицы по заданному числу обусловленности
// это удобно, т.к. здесь cond = d_max / d_min, где
// d_max и d_min - максимальный и минимальный элементы на диагонали
Matrix<double> CreateDiagWithCond(size_t n, double cond_target) {
    Matrix<double> D(n, n);
    double d_max = 1000.0;
    double d_min = d_max / cond_target;
    
    for (size_t i = 0; i < n; ++i) {
        double ratio = static_cast<double>(i) / static_cast<double>(n - 1);
        D(i, i) = d_max - ratio * (d_max - d_min);
    }
    return D;
}

// генерация случайной ортогональной матрицы с помощью преобразования Кэли
// Q = (I - S)(I + S)^{-1}, где S - случайная кососимметричная матрица, т.е. S^T = -S
// I - единичная матрица
// Q^T Q = ((I+S)^-1)^T (I-S)^T (I-S) (I+S)^-1, но знаем что (I-S)^T = I + S и (I+S)^T = I - S, 
// тогда Q^T Q = I (после сокращений всех) 
Matrix<double> CreateRandomOrthogonal(size_t n, unsigned int seed = 42) {
    Matrix<double> S(n, n);
    std::mt19937 gen(seed);
    std::normal_distribution<double> dis(0.0, 1.0);
    
    // заполняем кососимметричную матрицу S случайными числами
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            double val = dis(gen);
            S(i, j) = val;
            S(j, i) = -val;
        }
    }
    
    // создаем (I + S) и (I - S)
    Matrix<double> I_plus_S(n, n);
    Matrix<double> I_minus_S(n, n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            // на диагональ единицы, на недиагональ добавляем соответствующие значения
            double diag = (i == j) ? 1.0 : 0.0;
            I_plus_S(i, j) = diag + S(i, j);
            I_minus_S(i, j) = diag - S(i, j);
        }
    }
    
    // решаем (I + S) * Q = (I - S) по столбцам
    // то есть представляем решение как (I + S) (Q)_{*j} = (I - S)_{*j}
    Matrix<double> Q(n, n);
    // перебираем столбцы от 0 до n-1
    for (size_t j = 0; j < n; ++j) {
        std::vector<double> col_rhs(n); // столбец j левой части
        for (size_t i = 0; i < n; ++i) col_rhs[i] = I_minus_S(i, j);
        std::vector<double> col_Q = I_plus_S.SolveGaussByRow(col_rhs);
        for (size_t i = 0; i < n; ++i) Q(i, j) = col_Q[i];
    }

    return Q;
}


// создание матрицы A = Q * D * Q^T с заданным числом обусловленности
// возвращает саму матрицу и "худшее" направление (т.е. последний столбец Q)
MatrixWithWorstDir CreateDenseWithCond(size_t n, double cond_target, unsigned int seed = 42) {
    Matrix<double> Q = CreateRandomOrthogonal(n, seed); 
    
    Matrix<double> D = CreateDiagWithCond(n, cond_target);
    
    Matrix<double> QD(n, n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            QD(i, j) = Q(i, j) * D(j, j);
        }
    }
    
    Matrix<double> A(n, n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += QD(i, k) * Q(j, k); 
            }
            A(i, j) = sum;
        }
    }
    
    // извлекаем последний столбец Q (индекс n-1)
    // именно ему соответствует минимальный элемент d_min на диагонали D
    std::vector<double> worst_dir(n);
    for (size_t i = 0; i < n; ++i) {
        worst_dir[i] = Q(i, n - 1);
    }
    
    return {A, worst_dir};
}

// создаем матрицу Гильберта (в презентации она была примером плохообусловленной матрциы)
Matrix<double> CreateHilbert(size_t n) {
    Matrix<double> H(n, n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            H(i, j) = 1.0 / static_cast<double>(i + j + 1);
        }
    }
    return H;
}

double GetHilbertCond(size_t dimension) {
    // табличные данные, т.к. гильбертова матрица однозначно строится по формуле
    return dimension == 10 ? 3.5357439251992000000000000000000000000000e+13 : 0;
}

// создаем случайный вектор delta_b такой, что ||delta_b||/||b||= заданная относительная норма возмущения
std::vector<double> GeneratePerturbation(
    const std::vector<double>& b,
    double rel_perturbation_target,
    unsigned int seed = 42
) {
    size_t n = b.size();
    std::vector<double> delta_b(n);

    std::mt19937 gen(seed); // генератор случайных чисел с семечком seed
    std::uniform_real_distribution<double> dis(-1.0, 1.0); // равномерное распределение от -1 до 1

    // заполняем вектор возмущения случайными числами из этого диапазона (каждая компонента теперь лежит в [-1, 1])
    for (size_t i = 0; i < n; ++i) {
        delta_b[i] = dis(gen);
    }

    // считаем нормы
    double current_norm = VecNormInf(delta_b);
    double b_norm = VecNormInf(b);
    
    // если случайно получился околонулевой вектор, то поправляем его вручную (чтобы избежать деления на 0 в будущем)
    if (b_norm < 1e-15) b_norm = 1.0; 
    
    // коэффициент во сколько хотим масштабировать delta_b, чтобы получить необходимое отн. возмущение
    double scale = (rel_perturbation_target * b_norm) / current_norm;

    for (size_t i = 0; i < n; ++i) {
        delta_b[i] *= scale;
    }

    return delta_b;
}

void SaveToCSV(const std::vector<Data>& d, const std::string& filename) {
    std::ofstream csv(filename);
    csv << "type,cond,rel_per,delta_b_norm,rel_err,abs_err,rel_discrep,dimension\n";

    for (const auto& el : d) {
        csv << el.type << ","
            << el.cond_A << ","
            << el.rel_per << ","
            << el.delta_b_norm << ","
            << el.rel_err << ","
            << el.abs_err << ","
            << el.rel_discrep << ","
            << el.n << "\n";
    }
}

void SaveTimeToCSV(const std::vector<TimeData>& data, const std::string& filename) {
    std::ofstream csv(filename);
    csv << "dimension,time_ms\n";
    for (const auto& el : data) {
        csv << el.n << "," << el.time_ms << "\n";
    }
}

// зависимость погрешности и невязки от числа обусловленности
std::vector<Data> RunExperiment1() {
    std::cout << "Experiment 1 started (Method of Rotations)\n";
    
    double cond_start = 1e0;
    double cond_end = 1e15;
    double cond_mult_step = 10;
    size_t dimension = 10;
    
    std::vector<double> x_true(dimension, 1.0);
    std::vector<Data> results;
    
    for (double cond = cond_start; cond <= cond_end; cond *= cond_mult_step) {
        Data data;
        data.type = "Orthogonal";
        data.n = dimension;
        
        Matrix<double> A = CreateDenseWithCond(dimension, cond).A;
        std::vector<double> b = A * x_true;
        
        // метод вращений (он называется метод Гивенса)
        std::vector<double> x0 = A.SolveGivens(b);
        
        data.cond_A = cond;
        data.rel_err = VecNormInf(x_true - x0) / VecNormInf(x_true);
        data.rel_discrep = VecNormInf(A * x0 - b) / VecNormInf(b);
        data.rel_per = 0.0; // в эксперименте возмущения нет, изучаем машинную погрешность

        results.push_back(data);
    }
    
    SaveToCSV(results, "first_givens.csv");
    std::cout << "Experiment 1 completed successfully\n";
    return results;
}

// влияние возмущения delta_b для хорошо и плохо обусловленной матриц
std::vector<Data> RunExperiment2() {
    std::cout << "Experiment 2 started\n";
    
    size_t n_exp2 = 10;
    double cond_H = GetHilbertCond(n_exp2);
    Matrix<double> H = CreateHilbert(n_exp2);
    
    double cond_W = 10.0;
    Matrix<double> A_well = CreateDenseWithCond(n_exp2, cond_W).A;

    std::vector<double> rel_perturbations = {0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10};
    std::vector<Data> results;

    // хорошо обусловленная
    std::vector<double> x_true_w(n_exp2, 1.0);
    std::vector<double> b_w = A_well * x_true_w;
    std::vector<double> x0_w = A_well.SolveGivens(b_w); // x^- при delta_b = 0

    // плохо обусловленная (Гильберта)
    std::vector<double> x_true_h(n_exp2, 1.0);
    std::vector<double> b_h = H * x_true_h;
    std::vector<double> x0_h = H.SolveGivens(b_h); // x^- при delta_b = 0

    for (double pert : rel_perturbations) {
        // хорошо обусловленная
        std::vector<double> delta_b_w = GeneratePerturbation(b_w, pert, 100);
        std::vector<double> b_new_w = b_w + delta_b_w;
        std::vector<double> x_new_w = A_well.SolveGivens(b_new_w);
        
        Data data_w;
        data_w.type = "WellConditioned";
        data_w.cond_A = cond_W;
        data_w.rel_per = pert;

        // относительная погрешность относительно численного решения x0_w
        data_w.rel_err = VecNormInf(x_new_w - x0_w) / VecNormInf(x0_w);
        data_w.n = n_exp2;
        results.push_back(data_w);

        // плохо обусловленная
        std::vector<double> delta_b_h = GeneratePerturbation(b_h, pert, 101);
        std::vector<double> b_new_h = b_h + delta_b_h;
        std::vector<double> x_new_h = H.SolveGivens(b_new_h);
        
        Data data_h;
        data_h.type = "Hilbert";
        data_h.cond_A = cond_H;
        data_h.rel_per = pert;
        data_h.rel_err = VecNormInf(x_new_h - x0_h) / VecNormInf(x0_h);
        data_h.n = n_exp2;
        results.push_back(data_h);
    }
    
    SaveToCSV(results, "second_givens.csv");
    std::cout << "Experiment 2 completed successfully\n";
    return results;
}

// проверка достижимости оценки погрешности
std::vector<Data> RunExperiment3() {
    std::cout << "Experiment 3 started\n";
    
    size_t n = 10;
    double cond_target = 1e6;
    
    // создаем ДИАГОНАЛЬНУЮ матрицу с заданным числом обусловленности
    // для диагональной матрицы все нормы числа обусловленности совпадают
    Matrix<double> A(n, n);
    double d_max = 1000.0;
    double d_min = d_max / cond_target;
    
    for (size_t i = 0; i < n; ++i) {
        double ratio = static_cast<double>(i) / static_cast<double>(n - 1);
        A(i, i) = d_max - ratio * (d_max - d_min);
    }
    
    // выбираем x_true = e_1 (первый базисный вектор)
    // это направление максимального растяжения матрицей A
    std::vector<double> x_true(n, 0.0);
    x_true[0] = 1.0;
    
    std::vector<double> b = A * x_true; // b = (d_max, 0, 0, ..., 0)^T
    std::vector<double> x0 = A.SolveGivens(b);
    
    double b_norm = VecNormInf(b);
    double x0_norm = VecNormInf(x0);
    double rel_pert_target = 1e-6;
    
    std::vector<Data> results;
    
    // случайные возмущения (Монте-Карло) для сравнения
    int num_trials = 5000;
    double max_empirical_cond = 0.0;
    
    for (int i = 0; i < num_trials; ++i) {
        std::vector<double> delta_b = GeneratePerturbation(b, rel_pert_target, 1000 + i);
        std::vector<double> b_new = b + delta_b;
        std::vector<double> x_new = A.SolveGivens(b_new);
        
        double delta_x_norm = VecNormInf(x_new - x0);
        double delta_b_norm = VecNormInf(delta_b);
        
        double k_emp = (delta_x_norm / x0_norm) / (delta_b_norm / b_norm);
        
        if (k_emp > max_empirical_cond) {
            max_empirical_cond = k_emp;
        }
        
        Data data;
        data.type = "RandomPerturbation";
        data.cond_A = cond_target;
        data.rel_per = rel_pert_target;
        data.rel_err = delta_x_norm / x0_norm;
        data.delta_b_norm = k_emp;
        data.n = n;
        results.push_back(data);
    }
    
    // целенаправленное возмущение
    // для диагональной матрицы "худшее" направление - это e_n (последний базисный вектор)
    // это направление минимального растяжения матрицей A (максимального для A^{-1})
    
    std::vector<double> delta_b_worst(n, 0.0);
    delta_b_worst[n - 1] = rel_pert_target * b_norm;    // ||delta_b||_inf = rel_pert_target * ||b||_inf
                                                        // delta_b = (0, 0, ..., rel_pert_target)
    
    std::vector<double> b_worst = b + delta_b_worst;
    std::vector<double> x_worst = A.SolveGivens(b_worst);
    
    double delta_x_worst_norm = VecNormInf(x_worst - x0);
    double delta_b_worst_norm = VecNormInf(delta_b_worst);
    
    double k_emp_worst = (delta_x_worst_norm / x0_norm) / (delta_b_worst_norm / b_norm);
    
    std::cout << "Worst-case direction K_emp: " << k_emp_worst << "\n";
    
    Data worst_data;
    worst_data.type = "WorstCaseDirection";
    worst_data.cond_A = cond_target;
    worst_data.rel_per = rel_pert_target;
    worst_data.rel_err = delta_x_worst_norm / x0_norm;
    worst_data.delta_b_norm = k_emp_worst;
    worst_data.n = n;
    results.push_back(worst_data);

    // теоретический максимум для графика
    Data max_data;
    max_data.type = "TheoreticalMax(cond)";
    max_data.cond_A = cond_target;
    max_data.rel_per = rel_pert_target;
    max_data.rel_err = cond_target * rel_pert_target;
    max_data.delta_b_norm = cond_target;
    max_data.n = n;
    results.push_back(max_data);

    SaveToCSV(results, "third_givens.csv");
    std::cout << "Experiment 3 completed. Max random K_emp: " << max_empirical_cond 
              << " vs Worst-case K_emp: " << k_emp_worst 
              << " vs Theoretical cond: " << cond_target << "\n";
    return results;
}

int main() {
    RunExperiment1();
    RunExperiment2();
    RunExperiment3();
    
    std::cout << "all experiments completed\n";
    return 0;
}