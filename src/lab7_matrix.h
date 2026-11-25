#pragma once

#include <cstddef>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

// порог, ниже которого элемент считается нулевым
inline constexpr double EPS_ZERO = 1e-15; // eps zero

// плотная вещественная матрица, элементы хранятся по строкам в одном векторе
class Matrix {
public:
    Matrix() = default;

    // @brief создает нулевую матрицу заданного размера
    // @param rows число строк
    // @param cols число столбцов
    Matrix(size_t rows, size_t cols);

    // @brief создает квадратную диагональную матрицу по заданной диагонали
    // @param n размерность матрицы
    // @param diag значения на главной диагонали
    Matrix(size_t n, const std::vector<double>& diag);

    // @brief возвращает число строк
    // @return число строк матрицы
    size_t GetRows() const;

    // @brief возвращает число столбцов
    // @return число столбцов матрицы
    size_t GetCols() const;

    // @brief доступ к элементу по индексам без проверки границ
    // @param i индекс строки
    // @param j индекс столбца
    // @return константная ссылка на элемент
    const double& operator()(size_t i, size_t j) const;

    // @brief доступ к элементу по индексам без проверки границ
    // @param i индекс строки
    // @param j индекс столбца
    // @return ссылка на элемент
    double& operator()(size_t i, size_t j);

    // @brief транспонирует матрицу
    // @return новая матрица размера cols на rows
    Matrix Transpose() const;

    // @brief умножает матрицу на матрицу
    // @param other правая матрица, число ее строк должно совпадать с числом столбцов текущей
    // @return новая матрица размера rows на other.GetCols()
    Matrix Multiply(const Matrix& other) const;

    // @brief умножает матрицу на вектор
    // @param v вектор, длина должна совпадать с числом столбцов
    // @return вектор длины rows
    std::vector<double> MultiplyVector(const std::vector<double>& v) const;

    // @brief поэлементно складывает матрицы одинакового размера
    // @param other слагаемое
    // @return новая матрица
    Matrix operator+(const Matrix& other) const;

    // @brief поэлементно вычитает матрицы одинакового размера
    // @param other вычитаемое
    // @return новая матрица
    Matrix operator-(const Matrix& other) const;

    // @brief умножает матрицу на число
    // @param scalar множитель
    // @return новая матрица
    Matrix operator*(double scalar) const;

    // @brief считает норму Фробениуса
    // @return корень из суммы квадратов всех элементов
    double NormFrobenius() const;

    // @brief выводит матрицу в stdout
    void Print() const;

private:
    size_t rows = 0;
    size_t cols = 0;
    std::vector<double> data; // элементы матрицы по строкам
};

inline Matrix::Matrix(size_t rows, size_t cols) : rows(rows), cols(cols), data(rows * cols, 0.0) {}

inline Matrix::Matrix(size_t n, const std::vector<double>& diag) : Matrix(n, n) {
    const size_t count = diag.size() < n ? diag.size() : n;
    for (size_t i = 0; i != count; ++i) {
        (*this)(i, i) = diag[i];
    }
}

inline size_t Matrix::GetRows() const {
    return rows;
}

inline size_t Matrix::GetCols() const {
    return cols;
}

inline const double& Matrix::operator()(size_t i, size_t j) const {
    return data[cols * i + j];
}

inline double& Matrix::operator()(size_t i, size_t j) {
    return data[cols * i + j];
}

inline Matrix Matrix::Transpose() const {
    Matrix result(cols, rows);
    for (size_t i = 0; i != rows; ++i) {
        for (size_t j = 0; j != cols; ++j) {
            result(j, i) = (*this)(i, j);
        }
    }
    return result;
}

inline Matrix Matrix::Multiply(const Matrix& other) const {
    Matrix result(rows, other.cols);
    for (size_t i = 0; i != rows; ++i) {
        for (size_t k = 0; k != cols; ++k) {
            const double a_ik = (*this)(i, k);
            if (a_ik == 0.0) {
                continue; // нулевой множитель не дает вклад в строку
            }
            for (size_t j = 0; j != other.cols; ++j) {
                result(i, j) += a_ik * other(k, j);
            }
        }
    }
    return result;
}

inline std::vector<double> Matrix::MultiplyVector(const std::vector<double>& v) const {
    std::vector<double> result(rows, 0.0);
    const size_t count = v.size() < cols ? v.size() : cols;
    for (size_t i = 0; i != rows; ++i) {
        double sum = 0.0;
        for (size_t j = 0; j != count; ++j) {
            sum += (*this)(i, j) * v[j];
        }
        result[i] = sum;
    }
    return result;
}

inline Matrix Matrix::operator+(const Matrix& other) const {
    Matrix result(rows, cols);
    for (size_t i = 0; i != rows; ++i) {
        for (size_t j = 0; j != cols; ++j) {
            result(i, j) = (*this)(i, j) + other(i, j);
        }
    }
    return result;
}

inline Matrix Matrix::operator-(const Matrix& other) const {
    Matrix result(rows, cols);
    for (size_t i = 0; i != rows; ++i) {
        for (size_t j = 0; j != cols; ++j) {
            result(i, j) = (*this)(i, j) - other(i, j);
        }
    }
    return result;
}

inline Matrix Matrix::operator*(double scalar) const {
    Matrix result(rows, cols);
    for (size_t i = 0; i != rows; ++i) {
        for (size_t j = 0; j != cols; ++j) {
            result(i, j) = (*this)(i, j) * scalar;
        }
    }
    return result;
}

inline double Matrix::NormFrobenius() const {
    double sum = 0.0;
    for (size_t i = 0; i != rows; ++i) {
        for (size_t j = 0; j != cols; ++j) {
            const double value = (*this)(i, j);
            sum += value * value;
        }
    }
    return std::sqrt(sum);
}

inline void Matrix::Print() const {
    for (size_t i = 0; i != rows; ++i) {
        for (size_t j = 0; j != cols; ++j) {
            std::cout << (*this)(i, j) << " ";
        }
        std::cout << "\n";
    }
    std::cout << "\n";
}

// @brief строит единичную матрицу
// @param n размерность
// @return матрица E порядка n
inline Matrix CreateIdentity(size_t n) {
    Matrix result(n, n);
    for (size_t i = 0; i != n; ++i) {
        result(i, i) = 1.0;
    }
    return result;
}

// @brief складывает векторы поэлементно
// @param a первый вектор
// @param b второй вектор
// @return вектор длины a.size()
inline std::vector<double> operator+(const std::vector<double>& a, const std::vector<double>& b) {
    std::vector<double> result(a.size(), 0.0);
    const size_t count = a.size() < b.size() ? a.size() : b.size();
    for (size_t i = 0; i != count; ++i) {
        result[i] = a[i] + b[i];
    }
    return result;
}

// @brief вычитает векторы поэлементно
// @param a уменьшаемое
// @param b вычитаемое
// @return вектор длины a.size()
inline std::vector<double> operator-(const std::vector<double>& a, const std::vector<double>& b) {
    std::vector<double> result(a.size(), 0.0);
    const size_t count = a.size() < b.size() ? a.size() : b.size();
    for (size_t i = 0; i != count; ++i) {
        result[i] = a[i] - b[i];
    }
    return result;
}

// @brief скалярное произведение векторов
// @param a первый вектор
// @param b второй вектор
// @return сумма попарных произведений
inline double Dot(const std::vector<double>& a, const std::vector<double>& b) {
    double sum = 0.0;
    const size_t count = a.size() < b.size() ? a.size() : b.size();
    for (size_t i = 0; i != count; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

// @brief евклидова норма вектора
// @param v вектор
// @return квадратный корень из суммы квадратов компонент
inline double VecNorm2(const std::vector<double>& v) {
    return std::sqrt(Dot(v, v));
}

// @brief бесконечная норма вектора
// @param v вектор
// @return максимальный по модулю элемент
inline double VecNormInf(const std::vector<double>& v) {
    double result = 0.0;
    for (const double value : v) {
        const double magnitude = std::abs(value);
        if (magnitude > result) {
            result = magnitude;
        }
    }
    return result;
}

// @brief решает систему A x = b методом вращений Гивенса
// @param a квадратная матрица системы
// @param b вектор правой части
// @return вектор решения
inline std::vector<double> SolveGivens(const Matrix& a, std::vector<double> b) {
    Matrix work = a;
    const size_t n = work.GetRows();

    // прямой ход: вращениями обнуляем элементы ниже главной диагонали
    for (size_t k = 0; k + 1 < n; ++k) {
        for (size_t i = k + 1; i != n; ++i) {
            if (std::abs(work(i, k)) < EPS_ZERO) {
                continue; // элемент уже почти нулевой
            }

            const double length = std::hypot(work(k, k), work(i, k));
            const double cos_phi = work(k, k) / length;
            const double sin_phi = work(i, k) / length;

            for (size_t j = k; j != n; ++j) {
                const double upper = cos_phi * work(k, j) + sin_phi * work(i, j);
                const double lower = -sin_phi * work(k, j) + cos_phi * work(i, j);
                work(k, j) = upper;
                work(i, j) = lower;
            }

            const double rhs_upper = cos_phi * b[k] + sin_phi * b[i];
            const double rhs_lower = -sin_phi * b[k] + cos_phi * b[i];
            b[k] = rhs_upper;
            b[i] = rhs_lower;
        }
    }

    // обратный ход для верхней треугольной матрицы
    std::vector<double> x(n, 0.0);
    for (size_t i = n; i-- > 0;) {
        double sum = b[i];
        for (size_t j = i + 1; j != n; ++j) {
            sum -= work(i, j) * x[j];
        }
        if (std::abs(work(i, i)) < EPS_ZERO) {
            x[i] = 0.0; // вырожденный случай, делить нельзя
        } else {
            x[i] = sum / work(i, i);
        }
    }
    return x;
}

// @brief строит случайную ортогональную матрицу через преобразование Кэли
// @param n размерность матрицы
// @param gen генератор случайных чисел
// @return ортогональная матрица Q, для которой Q^T Q = E
inline Matrix CreateRandomOrthogonal(size_t n, std::mt19937& gen) {
    std::normal_distribution<double> normal(0.0, 1.0);

    // кососимметричная матрица S, из нее собираются E + S и E - S
    Matrix skew(n, n);
    for (size_t i = 0; i != n; ++i) {
        for (size_t j = i + 1; j != n; ++j) {
            const double value = normal(gen);
            skew(i, j) = value;
            skew(j, i) = -value;
        }
    }

    Matrix plus(n, n);  // матрица E + S
    Matrix minus(n, n); // матрица E - S
    for (size_t i = 0; i != n; ++i) {
        for (size_t j = 0; j != n; ++j) {
            const double identity = (i == j) ? 1.0 : 0.0;
            plus(i, j) = identity + skew(i, j);
            minus(i, j) = identity - skew(i, j);
        }
    }

    // Q ищем из равенства (E + S) Q = (E - S), решая систему по столбцам
    Matrix q(n, n);
    for (size_t j = 0; j != n; ++j) {
        std::vector<double> rhs(n, 0.0);
        for (size_t i = 0; i != n; ++i) {
            rhs[i] = minus(i, j);
        }
        const std::vector<double> column = SolveGivens(plus, rhs);
        for (size_t i = 0; i != n; ++i) {
            q(i, j) = column[i];
        }
    }
    return q;
}

// @brief строит симметричную матрицу с заданным спектром
// @param eigenvalues требуемые собственные числа
// @param gen генератор случайных чисел
// @return матрица Q D Q^T, где D диагональная с eigenvalues на диагонали
inline Matrix CreateSymmetricEigen(const std::vector<double>& eigenvalues, std::mt19937& gen) {
    const size_t n = eigenvalues.size();
    const Matrix q = CreateRandomOrthogonal(n, gen);
    const Matrix d(n, eigenvalues);
    return q.Multiply(d).Multiply(q.Transpose());
}
