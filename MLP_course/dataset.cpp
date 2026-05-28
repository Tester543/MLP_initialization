// dataset.cpp — реализация подготовки данных.
#include "dataset.h"
#include <cmath>
#include <random>
#include <algorithm>
 
// Точки каждого класса лежат вдоль отдельной спиральной ветви;
// ветви переплетены, поэтому набор нелинейно разделим.
void make_spiral(Matrix& X, std::vector<int>& y, int per_class, int classes) {
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.20);
    for (int c = 0; c < classes; ++c)
        for (int i = 0; i < per_class; ++i) {
            double r = static_cast<double>(i) / (per_class - 1);   // радиус 0..1
            double t = c * 4.0 + 4.0 * r + noise(rng);             // угол
            X.push_back({ r * std::sin(t), r * std::cos(t) });
            y.push_back(c);
        }
}
 
// Перед разбиением индексы перемешиваются.
void train_test_split(const Matrix& X, const std::vector<int>& y,
                      Matrix& X_tr, std::vector<int>& y_tr,
                      Matrix& X_te, std::vector<int>& y_te, double test_ratio) {
    int n = static_cast<int>(X.size());
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    std::mt19937 rng(123);
    std::shuffle(idx.begin(), idx.end(), rng);
 
    int n_test = static_cast<int>(n * test_ratio);
    for (int k = 0; k < n; ++k) {
        if (k < n_test) { X_te.push_back(X[idx[k]]); y_te.push_back(y[idx[k]]); }
        else            { X_tr.push_back(X[idx[k]]); y_tr.push_back(y[idx[k]]); }
    }
}
