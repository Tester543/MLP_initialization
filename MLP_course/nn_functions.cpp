// nn_functions.cpp — реализация базовых функций сети.
#include "nn_functions.h"
#include <cmath>
#include <algorithm>
 
// Умножение матриц: C = A * B.
Matrix matmul(const Matrix& A, const Matrix& B) {
    size_t rows = A.size(), inner = B.size(), cols = B[0].size();
    Matrix C(rows, std::vector<double>(cols, 0.0));
    for (size_t i = 0; i < rows; ++i)
        for (size_t k = 0; k < inner; ++k) {
            double a = A[i][k];
            for (size_t j = 0; j < cols; ++j) C[i][j] += a * B[k][j];
        }
    return C;
}
 
// Транспонирование матрицы.
Matrix transpose(const Matrix& A) {
    if (A.empty()) return {};
    Matrix T(A[0].size(), std::vector<double>(A.size()));
    for (size_t i = 0; i < A.size(); ++i)
        for (size_t j = 0; j < A[0].size(); ++j) T[j][i] = A[i][j];
    return T;
}
 
// ReLU: обнуляет отрицательные значения.
Matrix relu(const Matrix& Z) {
    Matrix A = Z;
    for (auto& row : A) for (auto& v : row) v = std::max(0.0, v);
    return A;
}
 
// Производная ReLU: 1 при x > 0, иначе 0.
Matrix relu_derivative(const Matrix& Z) {
    Matrix D = Z;
    for (auto& row : D) for (auto& v : row) v = (v > 0.0) ? 1.0 : 0.0;
    return D;
}
 
// Softmax; вычитание максимума защищает exp() от переполнения.
Matrix softmax(const Matrix& Z) {
    Matrix A = Z;
    for (auto& row : A) {
        double mx = *std::max_element(row.begin(), row.end());
        double sum = 0.0;
        for (auto& v : row) { v = std::exp(v - mx); sum += v; }
        for (auto& v : row) v /= sum;
    }
    return A;
}
 
// cross-entropy; 1e-12 защищает log от нуля.
double cross_entropy(const Matrix& pred, const Matrix& target) {
    double loss = 0.0;
    size_t n = target.size();
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < target[i].size(); ++j)
            loss -= target[i][j] * std::log(pred[i][j] + 1e-12);
    return loss / n;
}
 
// Кодирование меток в one-hot матрицу.
Matrix one_hot(const std::vector<int>& y, int num_classes) {
    Matrix Y(y.size(), std::vector<double>(num_classes, 0.0));
    for (size_t i = 0; i < y.size(); ++i) Y[i][y[i]] = 1.0;
    return Y;
}
 
// Доля верных ответов.
double accuracy(const std::vector<int>& pred, const std::vector<int>& truth) {
    int correct = 0;
    for (size_t i = 0; i < pred.size(); ++i) if (pred[i] == truth[i]) ++correct;
    return static_cast<double>(correct) / pred.size();
}
