#pragma once

#include <vector>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <stdexcept>

template <typename T>
class Matrix {
public:
    // --- конструкторы ---
    Matrix() = default;
    Matrix(size_t r, size_t c);
    Matrix(size_t r, size_t c, const std::vector<T>& v);

    // --- геттеры ---
    size_t GetRows() const;
    size_t GetCols() const;

    // --- операторы доступа ---
    const T& operator() (size_t i, size_t j) const;
    T& operator() (size_t i, size_t j);

    // --- математические методы ---
    T NormInf() const;
    
    // --- решение СЛАУ ---
    std::vector<T> SolveGaussByRow(std::vector<T> b) const;
    std::vector<T> SolveGivens(std::vector<T> b) const;

    // --- операции ---
    std::vector<T> operator*(const std::vector<T>& v) const;
    void Print();

private:
    size_t rows = 0;
    size_t cols = 0;
    std::vector<T> m;
};

template <typename T>
Matrix<T>::Matrix(size_t r, size_t c) : rows(r), cols(c) {
    m.resize(r * c, {});
}

template <typename T>
Matrix<T>::Matrix(size_t r, size_t c, const std::vector<T>& v) : rows(r), cols(c) {
    if (v.size() != r * c) {
        throw std::invalid_argument("Размер матрицы не совпадает с размером переданного массива.");
    }
    m.resize(r * c, {});
    for (size_t i = 0; i != r * c; ++i) {
        m[i] = v[i];
    }
}

template <typename T>
size_t Matrix<T>::GetRows() const {
    return rows;
}

template <typename T>
size_t Matrix<T>::GetCols() const {
    return cols;
}

template <typename T>
const T& Matrix<T>::operator() (size_t i, size_t j) const {
    return m[cols * i + j]; 
}

template <typename T>
T& Matrix<T>::operator() (size_t i, size_t j) {
    return m[cols * i + j];
}

template <typename T>
T Matrix<T>::NormInf() const {
    T res = {};
    for (size_t i = 0; i != this->GetRows(); ++i) {
        T sum = {};
        for (size_t j = 0; j != this->GetCols(); ++j) {
            sum += std::abs((*this)(i, j));
        }
        res = std::max(res, sum);
    }
    return res;
}

// метод гаусса с выбором ведущего элемента по строке [СТАРОЕ]
/*
    прямой ход:
    - на каждом шаге k ищем максимум в строке k
    - меняем столбцы местами (запоминаем в perm)
    - делим строку на ведущий элемент
    - обнуляем элементы ниже диагонали

    получаем верхнюю треугольную матрицу с единицами на диагонали

    обратный ход:
    - идем снизу вверх
    - находим x[n-1], x[n-2], ..., x[0]
    
    восстанавливаем порядок переменных через perm
    
    возвращаем решение
*/
template <typename T>
std::vector<T> Matrix<T>::SolveGaussByRow(std::vector<T> b) const {
    if (rows != cols) {
        throw std::runtime_error("Матрица должна быть квадратной");
    }
    if (b.size() != rows) {
        throw std::runtime_error("Размер вектора b не совпадает с размерностью матрицы");
    }

    size_t n = rows;
    Matrix<T> A(*this); // копия матрицы чтобы не менять оригинал
    
    // массив перестановок, в нем храним порядок какая переменная на каком месте
    std::vector<size_t> perm(n);
    for (size_t i = 0; i < n; ++i) {
        perm[i] = i;
    }
    
    for (size_t k = 0; k < n; ++k) {
        // ищем ведущий элемент в строке
        size_t max_col = k;
        T max_val = std::abs(A(k, k));
        
        for (size_t j = k + 1; j < n; ++j) {
            if (std::abs(A(k, j)) > max_val) {
                max_val = std::abs(A(k, j));
                max_col = j;
            }
        }
        
        if (max_val < T{1e-12}) {
            throw std::runtime_error("Матрица вырождена или близка к вырожденной");
        }
        
        // если максимум не на диагонали, то меняем столбцы местами
        if (max_col != k) {
            for (size_t i = 0; i < n; ++i) {
                std::swap(A(i, k), A(i, max_col));
            }
            std::swap(perm[k], perm[max_col]);
        }
        
        // нормализация ведущей строки (удобнее для обратного хода, чтобы не делить на диаг. элементы)
        T pivot = A(k, k);
        for (size_t j = k; j < n; ++j) {
            A(k, j) /= pivot;
        }
        b[k] /= pivot;
        
        // для каждой строки i ниже текущей исключаем переменную
        for (size_t i = k + 1; i < n; ++i) {
            T factor = A(i, k);
            for (size_t j = k; j < n; ++j) {
                A(i, j) -= factor * A(k, j);
            }
            b[i] -= factor * b[k];
        }
    }
    
    // обратын ход
    std::vector<T> x(n);
    for (long long i = static_cast<long long>(n) - 1; i >= 0; --i) {
        x[i] = b[i];
        for (size_t j = i + 1; j < n; ++j) {
            x[i] -= A(i, j) * x[j];
        }
    }
    
    // восстанавливаем порядок переменных
    std::vector<T> result(n);
    for (size_t i = 0; i < n; ++i) {
        result[perm[i]] = x[i];
    }
    
    return result;
}

template <typename T>
std::vector<T> Matrix<T>::operator*(const std::vector<T>& v) const {
    std::vector<T> result(rows, T{});
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            result[i] += (*this)(i, j) * v[j];
        }
    }
    return result;
}

template <typename T>
void Matrix<T>::Print() {
    for (size_t i = 0; i != this->GetRows(); ++i) {
        for (size_t j = 0; j != this->GetCols(); ++j) {
            std::cout << (*this)(i, j) << " ";
        }
        std::cout << "\n";
    }
    std::cout << "\n";
}


// векторные функции!

// операции сложения и вычитания для векторов
template <typename T>
std::vector<T> operator+(const std::vector<T>& a, const std::vector<T>& b) {
    std::vector<T> result(a.size());
    for (size_t i = 0; i < a.size(); ++i) result[i] = a[i] + b[i];
    return result;
}

template <typename T>
std::vector<T> operator-(const std::vector<T>& a, const std::vector<T>& b) {
    std::vector<T> result(a.size());
    for (size_t i = 0; i < a.size(); ++i) result[i] = a[i] - b[i];
    return result;
}

template <typename T>
T VecNormInf(const std::vector<T>& v) {
    T max_val = T{};
    for (const auto& x : v) {
        max_val = std::max(max_val, std::abs(x));
    }
    return max_val;
}

// решение СЛАУ методом вращений (Гивенса)
template <typename T>
std::vector<T> Matrix<T>::SolveGivens(std::vector<T> b) const {
    if (rows != cols) {
        throw std::runtime_error("Матрица должна быть квадратной");
    }
    if (b.size() != rows) {
        throw std::runtime_error("Размер вектора b не совпадает с размерностью матрицы");
    }

    Matrix<T> A(*this); // копия для вычислений без изменения оригинала

    // прямой ход: обнуление элементов ниже главной диагонали
    for (size_t k = 0; k < cols - 1; ++k) {
        for (size_t i = k + 1; i < rows; ++i) {
            if (std::abs(A(i, k)) < T{1e-15}) {
                continue; // элемент уже почти ноль, вращение не нужно
            }
            
            // вычисляем гипотенузу по актуальным значениям элементов
            T r = std::hypot(A(k, k), A(i, k));
            T c = A(k, k) / r; // cos
            T s = A(i, k) / r; // sin

            // применяем вращение к строкам k и i матрицы A (начиная с k-го столбца)
            for (size_t j = k; j < cols; ++j) {
                T temp_k = c * A(k, j) + s * A(i, j);
                T temp_i = -s * A(k, j) + c * A(i, j);
                A(k, j) = temp_k;
                A(i, j) = temp_i;
            }

            // применяем вращение к вектору правой части b
            T temp_bk = c * b[k] + s * b[i];
            T temp_bi = -s * b[k] + c * b[i];
            b[k] = temp_bk;
            b[i] = temp_bi;
        }
    }

    // обратный ход для верхнетреугольной матрицы
    std::vector<T> x(rows);
    for (long long i = static_cast<long long>(rows) - 1; i >= 0; --i) {
        T sum = b[i]; //
        for (size_t j = i + 1; j < rows; ++j) {
            sum -= A(i, j) * x[j]; //
        }
        // защита от деления на ноль на диагонали
        if (std::abs(A(i, i)) < T{1e-15}) {
            throw std::runtime_error("Матрица вырождена или близка к вырожденной");
        }
        x[i] = sum / A(i, i); //
    }

    return x;
}