// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

#ifndef JSONFLOAT_H
#define JSONFLOAT_H
#include <cstdio>
#include <cstdlib>

namespace bayesnet {
    // The double that a float hyperparameter is reported as in JSON: the one
    // with the shortest decimal form that gives the float back. A plain
    // conversion would report the 0.03f of KDB as 0.029999999329447746.
    inline double jsonFloat(float value)
    {
        char buffer[32];
        for (int precision = 1; precision <= 9; ++precision) {
            std::snprintf(buffer, sizeof(buffer), "%.*g", precision, static_cast<double>(value));
            if (std::strtof(buffer, nullptr) == value) {
                return std::strtod(buffer, nullptr);
            }
        }
        return static_cast<double>(value);
    }
}
#endif // JSONFLOAT_H
