// mlp.h — класс многослойного персептрона.
#ifndef MLP_H
#define MLP_H
#include <vector>
#include "nn_functions.h"
 
class MLP {
public:
    // sizes — размеры слоёв, например {2, 64, 32, 3};
    // learning_rate — шаг градиентного спуска; seed — зерно ГСЧ.
    MLP(const std::vector<int>& sizes, double learning_rate, unsigned seed);
 
    Matrix forward(const Matrix& X);   // прямое распространение
    void backward(const Matrix& Y);    // обратное распространение
    void update();                     // шаг градиентного спуска
    std::vector<int> predict(const Matrix& X);   // предсказание меток
 
    // Обучение мини-пакетным градиентным спуском.
    void fit(const Matrix& X, const std::vector<int>& y,
             int epochs, int batch_size,
             const Matrix& X_val, const std::vector<int>& y_val);
 
private:
    std::vector<int> layer_sizes;              // размеры слоёв
    double lr;                                 // скорость обучения
    int num_layers;                            // число слоёв с весами
    std::vector<Matrix> weights;               // матрицы весов
    std::vector<std::vector<double>> biases;   // векторы смещений
    std::vector<Matrix> z_values;              // кэш значений до активации
    std::vector<Matrix> activations;           // кэш значений после активации
    std::vector<Matrix> grads_w;               // градиенты по весам
    std::vector<std::vector<double>> grads_b;  // градиенты по смещениям
};
 
#endif // MLP_H
