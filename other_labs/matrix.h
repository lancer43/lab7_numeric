#pragma once

#include <vector>
#include <cmath>
#include <algorithm>
#include <random>

// матрица вещественных чисел, хранится по строкам в std::vector
class Matrix {
public:
    Matrix() = default;
    Matrix(size_t r, size_t c);
    Matrix(size_t n, const std::vector<double>& diag); // квадратная диагональная матрица

    size_t GetRows() const;
    size_t GetCols() const;

    const double& operator()(size_t i, size_t j) const;
    double& operator()(size_t i, size_t j);

    double NormFrobenius() const;

    Matrix Transpose() const;
    Matrix Multiply(const Matrix& other) const;
    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;
    Matrix operator*(double scalar) const;

    // решение СЛАУ Ax = b методом вращений (Гивенса), используется генератором ортогональных матриц
    std::vector<double> SolveGivens(std::vector<double> b) const;

private:
    size_t rows = 0;
    size_t cols = 0;
    std::vector<double> m;
};

inline Matrix::Matrix(size_t r, size_t c) : rows(r), cols(c), m(r * c, 0.0) {}

inline Matrix::Matrix(size_t n, const std::vector<double>& diag) : Matrix(n, n) {
    for (size_t i = 0; i != n; ++i) {
        m[i * cols + i] = diag[i];
    }
}

inline size_t Matrix::GetRows() const {
    return rows;
}

inline size_t Matrix::GetCols() const {
    return cols;
}

inline const double& Matrix::operator()(size_t i, size_t j) const {
    return m[cols * i + j];
}

inline double& Matrix::operator()(size_t i, size_t j) {
    return m[cols * i + j];
}

inline double Matrix::NormFrobenius() const {
    double sum = 0.0;
    for (const double& x : m) {
        sum += x * x;
    }
    return std::sqrt(sum);
}

inline Matrix Matrix::Transpose() const {
    Matrix res(cols, rows);
    for (size_t i = 0; i != rows; ++i) {
        for (size_t j = 0; j != cols; ++j) {
            res(j, i) = (*this)(i, j);
        }
    }
    return res;
}

inline Matrix Matrix::Multiply(const Matrix& other) const {
    Matrix res(rows, other.cols);
    for (size_t i = 0; i != rows; ++i) {
        for (size_t k = 0; k != cols; ++k) {
            const double a_ik = (*this)(i, k);
            if (a_ik == 0.0) {
                continue;
            }
            for (size_t j = 0; j != other.cols; ++j) {
                res(i, j) += a_ik * other(k, j);
            }
        }
    }
    return res;
}

inline Matrix Matrix::operator+(const Matrix& other) const {
    Matrix res(rows, cols);
    for (size_t idx = 0; idx != m.size(); ++idx) {
        res.m[idx] = m[idx] + other.m[idx];
    }
    return res;
}

inline Matrix Matrix::operator-(const Matrix& other) const {
    Matrix res(rows, cols);
    for (size_t idx = 0; idx != m.size(); ++idx) {
        res.m[idx] = m[idx] - other.m[idx];
    }
    return res;
}

inline Matrix Matrix::operator*(double scalar) const {
    Matrix res(rows, cols);
    for (size_t idx = 0; idx != m.size(); ++idx) {
        res.m[idx] = m[idx] * scalar;
    }
    return res;
}

// решение СЛАУ методом вращений (Гивенса)
/*
    прямой ход: для каждого столбца k обнуляем элементы ниже диагонали парными вращениями строк
    обратный ход: решаем полученную верхнетреугольную систему
*/
inline std::vector<double> Matrix::SolveGivens(std::vector<double> b) const {
    Matrix A(*this); // копия чтобы не менять оригинал
    const size_t n = rows;

    for (size_t k = 0; k + 1 < n; ++k) {
        for (size_t i = k + 1; i < n; ++i) {
            if (std::abs(A(i, k)) < 1e-15) {
                continue; // элемент уже почти ноль, вращение не нужно
            }

            const double r = std::hypot(A(k, k), A(i, k));
            const double c = A(k, k) / r; // cos
            const double s = A(i, k) / r; // sin

            // применяем вращение к строкам k и i
            for (size_t j = k; j < n; ++j) {
                const double temp_k = c * A(k, j) + s * A(i, j);
                const double temp_i = -s * A(k, j) + c * A(i, j);
                A(k, j) = temp_k;
                A(i, j) = temp_i;
            }

            const double temp_bk = c * b[k] + s * b[i];
            const double temp_bi = -s * b[k] + c * b[i];
            b[k] = temp_bk;
            b[i] = temp_bi;
        }
    }

    // обратный ход для верхнетреугольной матрицы
    std::vector<double> x(n);
    for (size_t i = n; i-- > 0;) {
        double sum = b[i];
        for (size_t j = i + 1; j < n; ++j) {
            sum -= A(i, j) * x[j];
        }
        x[i] = sum / A(i, i);
    }

    return x;
}

// генерация случайной ортогональной матрицы размерности n через преобразование Кэли
// Q = (I - S)(I + S)^{-1}, где S - случайная кососимметричная матрица
inline Matrix CreateRandomOrthogonal(size_t n, std::mt19937& gen) {
    std::normal_distribution<double> dis(0.0, 1.0);

    Matrix S(n, n);
    for (size_t i = 0; i != n; ++i) {
        for (size_t j = i + 1; j != n; ++j) {
            const double val = dis(gen);
            S(i, j) = val;
            S(j, i) = -val;
        }
    }

    // собираем I + S и I - S
    Matrix i_plus_s(n, n);
    Matrix i_minus_s(n, n);
    for (size_t i = 0; i != n; ++i) {
        for (size_t j = 0; j != n; ++j) {
            const double diag = (i == j) ? 1.0 : 0.0;
            i_plus_s(i, j) = diag + S(i, j);
            i_minus_s(i, j) = diag - S(i, j);
        }
    }

    // решаем (I + S) * Q = (I - S) по столбцам
    Matrix Q(n, n);
    for (size_t j = 0; j != n; ++j) {
        std::vector<double> col_rhs(n);
        for (size_t i = 0; i != n; ++i) {
            col_rhs[i] = i_minus_s(i, j);
        }
        std::vector<double> col_Q = i_plus_s.SolveGivens(col_rhs);
        for (size_t i = 0; i != n; ++i) {
            Q(i, j) = col_Q[i];
        }
    }

    return Q;
}

// создание симметричной матрицы A = Q * D * Q^T с заданным вектором собственных чисел
inline Matrix CreateSymmetricEigen(const std::vector<double>& eigenvalues, std::mt19937& gen) {
    const size_t n = eigenvalues.size();
    const Matrix Q = CreateRandomOrthogonal(n, gen);
    const Matrix D(n, eigenvalues);
    return Q.Multiply(D).Multiply(Q.Transpose());
}
