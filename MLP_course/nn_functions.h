// nn_functions.h — базовые функции сети.
#ifndef NN_FUNCTIONS_H
#define NN_FUNCTIONS_H
#include <vector>
 
// Тип «матрица»: строки — объекты выборки, столбцы — признаки.
using Matrix = std::vector<std::vector<double>>;
 
// Матричные операции.
Matrix matmul(const Matrix& A, const Matrix& B);   // умножение C = A * B
Matrix transpose(const Matrix& A);                 // транспонирование
 
// Функции активации.
Matrix relu(const Matrix& Z);             // ReLU: max(0, x)
Matrix relu_derivative(const Matrix& Z);  // производная ReLU
Matrix softmax(const Matrix& Z);          // softmax (построчно)
 
// Функция потерь и вспомогательные функции.
double cross_entropy(const Matrix& pred, const Matrix& target);
Matrix one_hot(const std::vector<int>& y, int num_classes);
double accuracy(const std::vector<int>& pred, const std::vector<int>& truth);
 
#endif // NN_FUNCTIONS_H
