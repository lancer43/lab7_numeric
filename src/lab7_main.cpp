#include "qr_solver.h"

#include <iostream>

// @brief точка запуска программы
// @return код завершения
int main() {
    ExperimentConfig cfg;
    cfg.gen.seed(42);

    RunExperiment1(cfg);
    RunExperiment2(cfg);
    RunExperiment3(cfg);
    ExportAnimationData(cfg);

    std::cout << "all experiments completed\n";
    return 0;
}
