// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2024 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

#ifndef SMOOTHING_H
#define SMOOTHING_H
#include <string>
namespace bayesnet {
    // How the probability tables are smoothed. A value: it carries the kind of
    // smoothing and its parameter, and it holds the formula, so that the
    // engines ask it for the pseudocount instead of deciding by themselves.
    //
    //   ADDITIVE(alpha)   adds alpha instances to every cell of a table
    //   M_ESTIMATE(m)     adds m instances to a table, shared among its cells
    //
    // Both are stated in instances and applied in units of weight: with W the
    // sum of the weights and N the number of instances, an instance is worth
    // W / N. The estimate of a cell is (count + cell) / (sum + total).
    class Smoothing {
    public:
        enum class Kind {
            ADDITIVE,
            M_ESTIMATE
        };
        // Additive smoothing with alpha = 1
        Smoothing() = default;
        static Smoothing additive(double alpha = 1.0);
        static Smoothing mEstimate(double m = 1.0);
        // The same as additive(0)
        static Smoothing none();
        // kind is ADDITIVE, M_ESTIMATE or NONE, in any case. The labels of
        // 1.5.1 (ORIGINAL, LAPLACE, CESTNIK) throw std::invalid_argument with
        // what replaces them
        static Smoothing fromString(const std::string& kind, double value = 1.0);
        // Pseudocount of a cell of a table whose distributed variable has
        // `cardinality` values, in units of weight
        double cell(int cardinality, double weightSum, double numInstances) const;
        // Mass that the smoothing adds to the denominator of that table
        double total(int cardinality, double weightSum, double numInstances) const;
        // Whether the AnDE family estimates the root (class and super-parents)
        // as a joint probability (M_ESTIMATE, as Webb does) or factorized
        bool jointRoot() const { return kind_ == Kind::M_ESTIMATE; }
        Kind kind() const { return kind_; }
        double value() const { return value_; }
        // ADDITIVE(1), M_ESTIMATE(0.5)...
        std::string toString() const;
        bool operator==(const Smoothing& other) const { return kind_ == other.kind_ && value_ == other.value_; }
        bool operator!=(const Smoothing& other) const { return !(*this == other); }
    private:
        Smoothing(Kind kind, double value) : kind_(kind), value_(value) {}
        Kind kind_ = Kind::ADDITIVE;
        double value_ = 1.0;
    };
}
#endif // SMOOTHING_H
