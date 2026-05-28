// main.cpp — основная программа. Объединяет модули nn_functions,
// mlp и dataset. Сеть обучается на наборе данных «спираль».
//
// Сборка:  g++ -O2 -std=c++17 *.cpp -o mlp
// Запуск:  ./mlp
#include <iostream>
#include <iomanip>
#include <vector>
#include "nn_functions.h"
#include "mlp.h"
#include "dataset.h"
 
int main() {
    // Шаг 1. Набор данных «спираль» (3 класса, 150 точек на класс).
    Matrix X;
    std::vector<int> y;
    make_spiral(X, y, 150, 3);
    std::cout << "Set size: " << X.size() << " objects, "
              << "2 features, 3 classes\n";
 
    // Шаг 2. Разбиение на обучающую (80%) и тестовую (20%) выборки.
    Matrix X_train, X_test;
    std::vector<int> y_train, y_test;
    train_test_split(X, y, X_train, y_train, X_test, y_test, 0.2);
 
    // Шаг 3. Создание и обучение сети 2 -> 64 -> 32 -> 3.
    MLP model({2, 64, 32, 3}, 0.05, 42);
    model.fit(X_train, y_train, 500, 32, X_test, y_test);
 
    // Шаг 4. Итоговая оценка качества.
    double train_acc = accuracy(model.predict(X_train), y_train);
    double test_acc  = accuracy(model.predict(X_test),  y_test);
    std::cout << "\n=== Results ===\n";
    std::cout << "Accuracy on training set: "
              << std::fixed << std::setprecision(4) << train_acc << "\n";
    std::cout << "Accuracy on test set:  "
              << std::fixed << std::setprecision(4) << test_acc << "\n";
    return 0;
}
