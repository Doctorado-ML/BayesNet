// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

// A model that is fitted again forgets its previous fit: it answers what a
// new model fitted on the same data answers.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <string>
#include "bayesnet/classifiers/SPODE.h"
#include "bayesnet/classifiers/XSPODE.h"
#include "bayesnet/classifiers/XSP2DE.h"
#include "bayesnet/ensembles/XA1DE.h"
#include "bayesnet/ensembles/XA2DE.h"
#include "TestUtils.h"

namespace {
    void requireSame(const std::vector<std::vector<double>>& actual, const std::vector<std::vector<double>>& expected)
    {
        REQUIRE(actual.size() == expected.size());
        for (size_t i = 0; i < actual.size(); ++i) {
            REQUIRE(actual[i] == expected[i]);
        }
    }
    // The answers are asked through BaseClassifier, as a user of the library
    // would (BayesNet#73)
    template <typename Model, typename Factory>
    void checkRefit(Factory create)
    {
        auto fit = [](bayesnet::BaseClassifier& clf, RawDatasets& raw) {
            clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
        };
        auto proba = [](bayesnet::BaseClassifier& clf, RawDatasets& raw) {
            return clf.predict_proba(raw.Xv);
        };
        SECTION("Twice with the same data")
        {
            auto raw = RawDatasets("iris", true);
            Model fresh = create();
            fit(fresh, raw);
            auto expected = proba(fresh, raw);
            Model clf = create();
            fit(clf, raw);
            fit(clf, raw);
            requireSame(proba(clf, raw), expected);
            REQUIRE(clf.getNumberOfStates() == fresh.getNumberOfStates());
        }
        SECTION("With another dataset before")
        {
            // glass has more features, more values and more classes than iris;
            // ecoli is fitted after iris, so that the tables shrink and grow
            auto glass = RawDatasets("glass", true);
            auto iris = RawDatasets("iris", true);
            auto ecoli = RawDatasets("ecoli", true);
            Model clf = create();
            fit(clf, glass);
            for (auto* raw : { &iris, &ecoli, &glass }) {
                Model fresh = create();
                fit(fresh, *raw);
                fit(clf, *raw);
                INFO("Dataset with " << raw->features.size() << " features and " << raw->nSamples << " instances");
                requireSame(proba(clf, *raw), proba(fresh, *raw));
                REQUIRE(clf.getNumberOfStates() == fresh.getNumberOfStates());
                REQUIRE(clf.score(raw->Xv, raw->yv) == fresh.score(raw->Xv, raw->yv));
            }
        }
    }
}
TEST_CASE("SPODE fitted again answers as a new one", "[Refit]")
{
    checkRefit<bayesnet::SPODE>([]() { return bayesnet::SPODE(1); });
}
TEST_CASE("XSpode fitted again answers as a new one", "[Refit][XSPODE]")
{
    checkRefit<bayesnet::XSpode>([]() { return bayesnet::XSpode(1); });
}
TEST_CASE("XSp2de fitted again answers as a new one", "[Refit][XSP2DE]")
{
    checkRefit<bayesnet::XSp2de>([]() { return bayesnet::XSp2de(0, 1); });
}
TEST_CASE("XA1DE fitted again answers as a new one", "[Refit][XA1DE]")
{
    checkRefit<bayesnet::XA1DE>([]() { return bayesnet::XA1DE(); });
}
TEST_CASE("XA2DE fitted again answers as a new one", "[Refit][XA2DE]")
{
    checkRefit<bayesnet::XA2DE>([]() { return bayesnet::XA2DE(); });
}
