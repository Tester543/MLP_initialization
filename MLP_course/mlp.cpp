// mlp.cpp — реализация методов класса MLP.
#include "mlp.h"
#include <cmath>
#include <random>
#include <algorithm>
#include <iostream>
#include <iomanip>
 
// Конструктор. Веса инициализируются методом Хе (дисперсия 2 / fan_in).
MLP::MLP(const std::vector<int>& sizes, double learning_rate, unsigned seed)
    : layer_sizes(sizes), lr(learning_rate) {
    num_layers = static_cast<int>(sizes.size()) - 1;
    std::mt19937 rng(seed);
    for (int i = 0; i < num_layers; ++i) {
        int fan_in = sizes[i], fan_out = sizes[i + 1];
        std::normal_distribution<double> dist(0.0, std::sqrt(2.0 / fan_in));
        Matrix W(fan_in, std::vector<double>(fan_out));
        for (auto& row : W) for (auto& v : row) v = dist(rng);
        weights.push_back(W);
        biases.push_back(std::vector<double>(fan_out, 0.0));
    }
}
 
// Прямое распространение: z = a * W + b, затем активация.
Matrix MLP::forward(const Matrix& X) {
    z_values.clear();
    activations.clear();
    activations.push_back(X);
    Matrix a = X;
    for (int i = 0; i < num_layers; ++i) {
        Matrix z = matmul(a, weights[i]);
        for (auto& row : z)
            for (size_t j = 0; j < row.size(); ++j) row[j] += biases[i][j];
        z_values.push_back(z);
        a = (i < num_layers - 1) ? relu(z)      // скрытые слои — ReLU
                                 : softmax(z);  // выходной слой — softmax
        activations.push_back(a);
    }
    return a;
}

// Обратное распространение. Для softmax + cross_entropy ошибка
// на выходе равна (pred - target).
void MLP::backward(const Matrix& Y) {
    int n = static_cast<int>(Y.size());
    grads_w.assign(num_layers, Matrix());
    grads_b.assign(num_layers, std::vector<double>());
 
    Matrix delta = activations.back();               // ошибка выходного слоя
    for (size_t i = 0; i < delta.size(); ++i)
        for (size_t j = 0; j < delta[i].size(); ++j)
            delta[i][j] = (delta[i][j] - Y[i][j]) / n;
 
    for (int i = num_layers - 1; i >= 0; --i) {      // обратный проход
        grads_w[i] = matmul(transpose(activations[i]), delta);
        grads_b[i].assign(weights[i][0].size(), 0.0);
        for (auto& row : delta)
            for (size_t j = 0; j < row.size(); ++j) grads_b[i][j] += row[j];
 
        if (i > 0) {   // перенос ошибки на предыдущий слой через ReLU'
            Matrix d_prev = matmul(delta, transpose(weights[i]));
            Matrix dz = relu_derivative(z_values[i - 1]);
            for (size_t r = 0; r < d_prev.size(); ++r)
                for (size_t c = 0; c < d_prev[r].size(); ++c) d_prev[r][c] *= dz[r][c];
            delta = d_prev;
        }
    }
}
 
// Шаг градиентного спуска.
void MLP::update() {
    for (int i = 0; i < num_layers; ++i) {
        for (size_t r = 0; r < weights[i].size(); ++r)
            for (size_t c = 0; c < weights[i][r].size(); ++c)
                weights[i][r][c] -= lr * grads_w[i][r][c];
        for (size_t j = 0; j < biases[i].size(); ++j)
            biases[i][j] -= lr * grads_b[i][j];
    }
}
 
// Предсказание меток: класс с максимальной вероятностью.
std::vector<int> MLP::predict(const Matrix& X) {
    Matrix probs = forward(X);
    std::vector<int> labels(probs.size());
    for (size_t i = 0; i < probs.size(); ++i) {
        int best = 0;
        for (size_t j = 1; j < probs[i].size(); ++j)
            if (probs[i][j] > probs[i][best]) best = static_cast<int>(j);
        labels[i] = best;
    }
    return labels;
}
 
// Обучение по эпохам с разбиением на мини-пакеты.
void MLP::fit(const Matrix& X, const std::vector<int>& y,
              int epochs, int batch_size,
              const Matrix& X_val, const std::vector<int>& y_val) {
    Matrix Y = one_hot(y, layer_sizes.back());
    int n = static_cast<int>(X.size());
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    std::mt19937 rng(0);
 
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        std::shuffle(idx.begin(), idx.end(), rng);   // перемешивание выборки
        for (int start = 0; start < n; start += batch_size) {
            int end = std::min(start + batch_size, n);
            Matrix Xb, Yb;
            for (int k = start; k < end; ++k) {
                Xb.push_back(X[idx[k]]); Yb.push_back(Y[idx[k]]);
            }
            forward(Xb);
            backward(Yb);
            update();
        }
        if (epoch == 1 || epoch % 100 == 0) {        // оценка качества
            double loss = cross_entropy(forward(X), Y);
            double train_acc = accuracy(predict(X), y);
            double val_acc = accuracy(predict(X_val), y_val);
            std::cout << "Epoche " << std::setw(4) << epoch
                      << " | loss: " << std::fixed << std::setprecision(4) << loss
                      << " | accurarcy (train): " << train_acc
                      << " | accurarcy (test): " << val_acc << "\n";
        }
    }
}
