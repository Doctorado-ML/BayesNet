// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

// The smoothing object of 2.0.0. Every expected value below is computed by
// hand from the definition, not taken from the library:
//
//   ADDITIVE(alpha):   cell = alpha * W / N           total = cell * cardinality
//   M_ESTIMATE(m):     cell = (m * W / N) / cardinality   total = m * W / N
//
// W is the sum of the weights and N the number of instances, so that the
// pseudocount is stated in instances and applied in units of weight.

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include "bayesnet/network/Smoothing.h"

using bayesnet::Smoothing;
using Catch::Matchers::ContainsSubstring;

TEST_CASE("Named constructors and what they report", "[Smoothing]")
{
    auto a = Smoothing::additive();
    REQUIRE(a.kind() == Smoothing::Kind::ADDITIVE);
    REQUIRE(a.value() == 1.0);
    REQUIRE(a.toString() == "ADDITIVE(1)");
    REQUIRE_FALSE(a.jointRoot());

    auto b = Smoothing::additive(0.5);
    REQUIRE(b.kind() == Smoothing::Kind::ADDITIVE);
    REQUIRE(b.value() == 0.5);
    REQUIRE(b.toString() == "ADDITIVE(0.5)");

    auto m = Smoothing::mEstimate();
    REQUIRE(m.kind() == Smoothing::Kind::M_ESTIMATE);
    REQUIRE(m.value() == 1.0);
    REQUIRE(m.toString() == "M_ESTIMATE(1)");
    REQUIRE(m.jointRoot());

    auto m2 = Smoothing::mEstimate(2.5);
    REQUIRE(m2.value() == 2.5);
    REQUIRE(m2.toString() == "M_ESTIMATE(2.5)");

    // none() is additive smoothing with alpha = 0
    auto n = Smoothing::none();
    REQUIRE(n.kind() == Smoothing::Kind::ADDITIVE);
    REQUIRE(n.value() == 0.0);
    REQUIRE(n == Smoothing::additive(0.0));
    REQUIRE(n.toString() == "ADDITIVE(0)");
}
TEST_CASE("The default is additive smoothing with alpha = 1", "[Smoothing]")
{
    Smoothing s;
    REQUIRE(s == Smoothing::additive(1.0));
    REQUIRE(s.kind() == Smoothing::Kind::ADDITIVE);
    REQUIRE(s.value() == 1.0);
}
TEST_CASE("Value semantics", "[Smoothing]")
{
    // A concrete class that is copied around, not a polymorphic hierarchy
    REQUIRE(std::is_copy_constructible<Smoothing>::value);
    REQUIRE(std::is_copy_assignable<Smoothing>::value);
    REQUIRE_FALSE(std::is_polymorphic<Smoothing>::value);
    // The old enumeration does not convert to it
    REQUIRE_FALSE(std::is_convertible<int, Smoothing>::value);
    REQUIRE_FALSE(std::is_convertible<double, Smoothing>::value);
    REQUIRE_FALSE(std::is_convertible<Smoothing::Kind, Smoothing>::value);

    auto a = Smoothing::additive(0.5);
    auto copy = a;
    REQUIRE(copy == a);
    REQUIRE(copy != Smoothing::additive(0.25));
    // Same value, different kind
    REQUIRE(Smoothing::additive(1.0) != Smoothing::mEstimate(1.0));
    copy = Smoothing::mEstimate(3.0);
    REQUIRE(copy.kind() == Smoothing::Kind::M_ESTIMATE);
    REQUIRE(copy.value() == 3.0);
    REQUIRE(a.kind() == Smoothing::Kind::ADDITIVE);
}
TEST_CASE("ADDITIVE: cell and total by hand", "[Smoothing]")
{
    // 150 instances, weights that add up to 1 (as every classifier of the
    // library normalizes them): one instance per cell is 1/150 of the mass
    auto a = Smoothing::additive();
    REQUIRE(a.cell(3, 1.0, 150.0) == 1.0 / 150.0);
    REQUIRE(a.total(3, 1.0, 150.0) == 3.0 / 150.0);
    // The cardinality does not change the cell, only the total
    REQUIRE(a.cell(7, 1.0, 150.0) == 1.0 / 150.0);
    REQUIRE(a.total(7, 1.0, 150.0) == 7.0 / 150.0);
    // Weights that add up to N: the pseudocount is alpha itself
    REQUIRE(a.cell(3, 150.0, 150.0) == 1.0);
    REQUIRE(a.total(3, 150.0, 150.0) == 3.0);
    // alpha = 0.5, 8 instances, weights adding up to 4: 0.5 * 4 / 8 = 0.25
    auto h = Smoothing::additive(0.5);
    REQUIRE(h.cell(2, 4.0, 8.0) == 0.25);
    REQUIRE(h.total(2, 4.0, 8.0) == 0.5);
    REQUIRE(h.total(5, 4.0, 8.0) == 1.25);
}
TEST_CASE("ADDITIVE: total is exactly cell times the cardinality", "[Smoothing]")
{
    // The engines of 1.5.1 computed the denominator as alpha * cardinality.
    // The object has to give the same bits, for any N.
    auto a = Smoothing::additive();
    for (double n : { 3.0, 7.0, 150.0, 214.0, 768.0, 4601.0, 20000.0 }) {
        double alpha = 1.0 / n;
        REQUIRE(a.cell(1, 1.0, n) == alpha);
        for (int card : { 1, 2, 3, 5, 7, 10, 26, 100 }) {
            REQUIRE(a.cell(card, 1.0, n) == alpha);
            REQUIRE(a.total(card, 1.0, n) == alpha * card);
        }
    }
}
TEST_CASE("M_ESTIMATE: cell and total by hand", "[Smoothing]")
{
    // m = 1, 8 instances, weights adding up to 8: a mass of 1 shared by the cells
    auto m = Smoothing::mEstimate();
    REQUIRE(m.cell(2, 8.0, 8.0) == 0.5);
    REQUIRE(m.cell(4, 8.0, 8.0) == 0.25);
    REQUIRE(m.total(2, 8.0, 8.0) == 1.0);
    REQUIRE(m.total(4, 8.0, 8.0) == 1.0);
    // The same with weights that add up to 1: everything is divided by 8
    REQUIRE(m.cell(2, 1.0, 8.0) == 0.0625);
    REQUIRE(m.cell(4, 1.0, 8.0) == 0.03125);
    REQUIRE(m.total(2, 1.0, 8.0) == 0.125);
    REQUIRE(m.total(4, 1.0, 8.0) == 0.125);
    // m = 3, 150 instances, weights adding up to 1, cardinality 3: (3/150)/3 = 1/150
    auto m3 = Smoothing::mEstimate(3.0);
    REQUIRE(m3.cell(3, 1.0, 150.0) == Catch::Approx(1.0 / 150.0).epsilon(1e-15));
    REQUIRE(m3.total(3, 1.0, 150.0) == 3.0 / 150.0);
    // The total does not depend on the cardinality
    REQUIRE(m3.total(11, 1.0, 150.0) == m3.total(2, 1.0, 150.0));
}
TEST_CASE("What LAPLACE and CESTNIK of 1.5.1 were, with weights that add up to 1", "[Smoothing]")
{
    // Line R5 of the register of intended numerical changes: LAPLACE added 1
    // per cell in units of weight, which is ADDITIVE with alpha = N; CESTNIK
    // added 1/cardinality, which is M_ESTIMATE with m = N. Exactly.
    for (double n : { 3.0, 7.0, 150.0, 214.0, 768.0, 4601.0 }) {
        for (int card : { 2, 3, 5, 7, 10, 26 }) {
            REQUIRE(Smoothing::additive(n).cell(card, 1.0, n) == 1.0);
            REQUIRE(Smoothing::additive(n).total(card, 1.0, n) == 1.0 * card);
            REQUIRE(Smoothing::mEstimate(n).cell(card, 1.0, n) == 1.0 / card);
            REQUIRE(Smoothing::mEstimate(n).total(card, 1.0, n) == 1.0);
        }
    }
}
TEST_CASE("Scale rule: the pseudocount follows the weights", "[Smoothing]")
{
    // Multiplying every weight by k multiplies the pseudocount by k, so the
    // smoothed estimate (count + cell) / (sum + total) does not change
    for (const auto& s : { Smoothing::additive(1.0), Smoothing::additive(0.3), Smoothing::mEstimate(1.0), Smoothing::mEstimate(4.0) }) {
        const double n = 20.0, count = 6.0, sum = 20.0;
        const int card = 4;
        double reference = (count + s.cell(card, n, n)) / (sum + s.total(card, n, n));
        for (double k : { 1.0 / n, 0.5, 2.0, 17.0 }) {
            double w = n * k;
            double estimate = (count * k + s.cell(card, w, n)) / (sum * k + s.total(card, w, n));
            REQUIRE(estimate == Catch::Approx(reference).epsilon(1e-14));
        }
    }
}
TEST_CASE("No smoothing adds nothing", "[Smoothing]")
{
    auto n = Smoothing::none();
    REQUIRE(n.cell(3, 1.0, 150.0) == 0.0);
    REQUIRE(n.total(3, 1.0, 150.0) == 0.0);
    REQUIRE(n.cell(3, 150.0, 150.0) == 0.0);
    REQUIRE(Smoothing::mEstimate(0.0).cell(3, 1.0, 150.0) == 0.0);
    REQUIRE(Smoothing::mEstimate(0.0).total(3, 1.0, 150.0) == 0.0);
}
TEST_CASE("Degenerate tables", "[Smoothing]")
{
    // Without instances or without cells there is nothing to smooth: the
    // engines of 1.5.1 used a pseudocount of 0 there, and so does the object
    for (const auto& s : { Smoothing::additive(), Smoothing::mEstimate() }) {
        REQUIRE(s.cell(3, 1.0, 0.0) == 0.0);
        REQUIRE(s.total(3, 1.0, 0.0) == 0.0);
        REQUIRE(s.cell(0, 1.0, 150.0) == 0.0);
        REQUIRE(s.total(0, 1.0, 150.0) == 0.0);
        REQUIRE(s.cell(-1, 1.0, 150.0) == 0.0);
        REQUIRE(s.total(-1, 1.0, 150.0) == 0.0);
        REQUIRE(s.cell(3, 0.0, 150.0) == 0.0);
        REQUIRE(s.total(3, 0.0, 150.0) == 0.0);
    }
}
TEST_CASE("Validation on construction", "[Smoothing]")
{
    REQUIRE_THROWS_AS(Smoothing::additive(-1.0), std::invalid_argument);
    REQUIRE_THROWS_WITH(Smoothing::additive(-1.0), ContainsSubstring("alpha") && ContainsSubstring("-1"));
    REQUIRE_THROWS_AS(Smoothing::mEstimate(-0.5), std::invalid_argument);
    REQUIRE_THROWS_WITH(Smoothing::mEstimate(-0.5), ContainsSubstring("m ") && ContainsSubstring("-0.5"));
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    REQUIRE_THROWS_AS(Smoothing::additive(nan), std::invalid_argument);
    REQUIRE_THROWS_AS(Smoothing::additive(inf), std::invalid_argument);
    REQUIRE_THROWS_AS(Smoothing::mEstimate(nan), std::invalid_argument);
    REQUIRE_THROWS_AS(Smoothing::mEstimate(inf), std::invalid_argument);
    REQUIRE_NOTHROW(Smoothing::additive(0.0));
    REQUIRE_NOTHROW(Smoothing::mEstimate(0.0));
    REQUIRE_NOTHROW(Smoothing::additive(1e6));
}
TEST_CASE("fromString", "[Smoothing]")
{
    REQUIRE(Smoothing::fromString("ADDITIVE") == Smoothing::additive(1.0));
    REQUIRE(Smoothing::fromString("ADDITIVE", 0.5) == Smoothing::additive(0.5));
    REQUIRE(Smoothing::fromString("M_ESTIMATE") == Smoothing::mEstimate(1.0));
    REQUIRE(Smoothing::fromString("M_ESTIMATE", 2.0) == Smoothing::mEstimate(2.0));
    REQUIRE(Smoothing::fromString("NONE") == Smoothing::none());
    // The value means nothing with NONE
    REQUIRE(Smoothing::fromString("NONE", 3.0) == Smoothing::none());
    // Platform and PyClassifiers may send any case
    REQUIRE(Smoothing::fromString("additive", 2.0) == Smoothing::additive(2.0));
    REQUIRE(Smoothing::fromString("m_estimate", 2.0) == Smoothing::mEstimate(2.0));
    REQUIRE(Smoothing::fromString("None") == Smoothing::none());
    // The value is validated as in the named constructors
    REQUIRE_THROWS_AS(Smoothing::fromString("ADDITIVE", -1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(Smoothing::fromString("M_ESTIMATE", -1.0), std::invalid_argument);
    // What toString writes without its value is what fromString reads
    for (const auto& s : { Smoothing::additive(0.5), Smoothing::mEstimate(2.0) }) {
        auto text = s.toString();
        auto name = text.substr(0, text.find('('));
        REQUIRE(Smoothing::fromString(name, s.value()) == s);
    }
}
TEST_CASE("fromString with the labels of 1.5.1 says what replaces them", "[Smoothing]")
{
    REQUIRE_THROWS_AS(Smoothing::fromString("ORIGINAL"), std::invalid_argument);
    REQUIRE_THROWS_WITH(Smoothing::fromString("ORIGINAL"),
        ContainsSubstring("ORIGINAL") && ContainsSubstring("2.0.0") && ContainsSubstring("ADDITIVE") && ContainsSubstring("value 1"));
    REQUIRE_THROWS_AS(Smoothing::fromString("LAPLACE"), std::invalid_argument);
    REQUIRE_THROWS_WITH(Smoothing::fromString("LAPLACE"),
        ContainsSubstring("LAPLACE") && ContainsSubstring("2.0.0") && ContainsSubstring("ADDITIVE") && ContainsSubstring("number of instances"));
    REQUIRE_THROWS_AS(Smoothing::fromString("CESTNIK"), std::invalid_argument);
    REQUIRE_THROWS_WITH(Smoothing::fromString("CESTNIK"),
        ContainsSubstring("CESTNIK") && ContainsSubstring("2.0.0") && ContainsSubstring("M_ESTIMATE") && ContainsSubstring("number of instances"));
    // In any case too
    REQUIRE_THROWS_WITH(Smoothing::fromString("original"), ContainsSubstring("ADDITIVE"));
    REQUIRE_THROWS_WITH(Smoothing::fromString("Cestnik", 1.0), ContainsSubstring("M_ESTIMATE"));
    // An unknown label lists the valid ones
    REQUIRE_THROWS_AS(Smoothing::fromString("LIDSTONE"), std::invalid_argument);
    REQUIRE_THROWS_WITH(Smoothing::fromString("LIDSTONE"),
        ContainsSubstring("LIDSTONE") && ContainsSubstring("ADDITIVE") && ContainsSubstring("M_ESTIMATE") && ContainsSubstring("NONE"));
    REQUIRE_THROWS_AS(Smoothing::fromString(""), std::invalid_argument);
}
