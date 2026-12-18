// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

#include <algorithm>
#include <cctype>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include "Smoothing.h"
namespace bayesnet {
    namespace {
        std::string number(double value)
        {
            std::ostringstream oss;
            oss << value;
            return oss.str();
        }
        void validate(const std::string& name, double value)
        {
            if (!std::isfinite(value) || value < 0.0) {
                throw std::invalid_argument("Smoothing: " + name + " must be a finite number greater than or equal to 0, and it is " + number(value));
            }
        }
    }
    Smoothing Smoothing::additive(double alpha)
    {
        validate("alpha", alpha);
        return Smoothing(Kind::ADDITIVE, alpha);
    }
    Smoothing Smoothing::mEstimate(double m)
    {
        validate("m", m);
        return Smoothing(Kind::M_ESTIMATE, m);
    }
    Smoothing Smoothing::none()
    {
        return Smoothing(Kind::ADDITIVE, 0.0);
    }
    Smoothing Smoothing::fromString(const std::string& kind, double value)
    {
        std::string label = kind;
        std::transform(label.begin(), label.end(), label.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        if (label == "ADDITIVE") return additive(value);
        if (label == "M_ESTIMATE") return mEstimate(value);
        if (label == "NONE") return none();
        const std::string gone = "Smoothing: " + label + " does not exist since BayesNet 2.0.0. ";
        if (label == "ORIGINAL") {
            throw std::invalid_argument(gone + "Use ADDITIVE with value 1, which gives the same result when the weights add up to 1");
        }
        if (label == "LAPLACE") {
            throw std::invalid_argument(gone + "With weights that add up to 1 it was ADDITIVE with a value equal to the number of instances");
        }
        if (label == "CESTNIK") {
            throw std::invalid_argument(gone + "With weights that add up to 1 it was M_ESTIMATE with a value equal to the number of instances");
        }
        throw std::invalid_argument("Smoothing: unknown kind '" + kind + "'. Valid kinds are ADDITIVE, M_ESTIMATE and NONE");
    }
    double Smoothing::total(int cardinality, double weightSum, double numInstances) const
    {
        if (cardinality <= 0 || numInstances <= 0.0) {
            return 0.0;
        }
        if (kind_ == Kind::M_ESTIMATE) {
            return value_ * weightSum / numInstances;
        }
        return cell(cardinality, weightSum, numInstances) * cardinality;
    }
    double Smoothing::cell(int cardinality, double weightSum, double numInstances) const
    {
        if (cardinality <= 0 || numInstances <= 0.0) {
            return 0.0;
        }
        double instance = value_ * weightSum / numInstances;
        return kind_ == Kind::M_ESTIMATE ? instance / cardinality : instance;
    }
    std::string Smoothing::toString() const
    {
        return std::string(kind_ == Kind::M_ESTIMATE ? "M_ESTIMATE" : "ADDITIVE") + "(" + number(value_) + ")";
    }
}
