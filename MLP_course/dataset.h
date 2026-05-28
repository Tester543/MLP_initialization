// dataset.h — подготовка данных.
#ifndef DATASET_H
#define DATASET_H
#include <vector>
#include "nn_functions.h"
 
// Генерация набора «спираль»: classes ветвей по per_class точек.
void make_spiral(Matrix& X, std::vector<int>& y, int per_class, int classes);
 
// Разбиение выборки на обучающую и тестовую части.
void train_test_split(const Matrix& X, const std::vector<int>& y,
                      Matrix& X_tr, std::vector<int>& y_tr,
                      Matrix& X_te, std::vector<int>& y_te, double test_ratio);
 
#endif // DATASET_H