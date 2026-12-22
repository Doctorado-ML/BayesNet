// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

// getHyperparameters: the hyperparameters a classifier is using, those by
// default included, so that who runs it can store them with the result
// (Platform#18). What it returns is what setHyperparameters takes.

#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>
#include "TestUtils.h"
#include "bayesnet/classifiers/KDB.h"
#include "bayesnet/classifiers/KDBLd.h"
#include "bayesnet/classifiers/SPODE.h"
#include "bayesnet/classifiers/SPODELd.h"
#include "bayesnet/classifiers/SPnDE.h"
#include "bayesnet/classifiers/TAN.h"
#include "bayesnet/classifiers/TANLd.h"
#include "bayesnet/classifiers/XSP2DE.h"
#include "bayesnet/classifiers/XSPODE.h"
#include "bayesnet/ensembles/A2DE.h"
#include "bayesnet/ensembles/AODE.h"
#include "bayesnet/ensembles/AODELd.h"
#include "bayesnet/ensembles/BoostA2DE.h"
#include "bayesnet/ensembles/BoostAODE.h"
#include "bayesnet/ensembles/XA1DE.h"
#include "bayesnet/ensembles/XA2DE.h"
#include "bayesnet/ensembles/XBA2DE.h"
#include "bayesnet/ensembles/XBAODE.h"
#include "bayesnet/utils/JsonFloat.h"

using json = nlohmann::json;
using Factory = std::function<std::unique_ptr<bayesnet::BaseClassifier>()>;

namespace {
    template <typename T, typename... Args>
    Factory make(Args... args)
    {
        return [=]() { return std::make_unique<T>(args...); };
    }
    const json LD_DEFAULTS = {
        { "ld_algorithm", "MDLP" }, { "ld_proposed_cuts", 0.0 }, { "mdlp_min_length", 3 },
        { "mdlp_max_depth", std::numeric_limits<int>::max() }, { "max_iterations", 10 }, { "verbose_convergence", false },
    };
    // Those of Boost by default: without seed and without select_features,
    // which have no value
    const json BOOST_DEFAULTS = {
        { "order", "desc" }, { "adaboost", "M1" }, { "weight_update", "BoostAODE" }, { "alpha_block", false },
        { "convergence", true }, { "convergence_best", false }, { "bisection", true }, { "threshold", -1.0 },
        { "maxTolerance", 3 }, { "predict_voting", false }, { "weightless", false }, { "block_update", false },
    };
    json merged(json base, const json& more)
    {
        base.update(more);
        return base;
    }
    json without(json base, const std::vector<std::string>& names)
    {
        for (const auto& name : names) base.erase(name);
        return base;
    }
    struct Model {
        Factory create;
        json defaults; // what a new object answers
        json changed;  // values other than the defaults, to set and read back
    };
    std::map<std::string, Model> models()
    {
        const json xba2de = merged(without(BOOST_DEFAULTS, { "bisection", "threshold", "block_update", "alpha_block" }),
            { { "beta", 1.0 }, { "max_memory_gb", 0.0 } });
        const json boostChanged = {
            { "order", "rand" }, { "seed", 7 }, { "adaboost", "SAMME" }, { "weight_update", "AdaBoost" },
            { "convergence", false }, { "convergence_best", true }, { "maxTolerance", 5 }, { "predict_voting", true },
            { "weightless", true },
        };
        const json boostSelect = merged(boostChanged,
            { { "select_features", "IWSS" }, { "threshold", 0.5 }, { "bisection", false }, { "alpha_block", true } });
        const json ldChanged = {
            { "ld_algorithm", "BINQ" }, { "ld_proposed_cuts", 0.1 }, { "mdlp_min_length", 5 }, { "mdlp_max_depth", 4 },
            { "max_iterations", 3 }, { "verbose_convergence", true },
        };
        return {
            { "TAN", { make<bayesnet::TAN>(), { { "parent", -1 } }, { { "parent", 2 } } } },
            { "KDB", { make<bayesnet::KDB>(2), { { "k", 2 }, { "theta", 0.03 } }, { { "k", 3 }, { "theta", 0.1 } } } },
            { "SPODE", { make<bayesnet::SPODE>(1), { { "parent", 1 } }, { { "parent", 3 } } } },
            { "SPnDE", { make<bayesnet::SPnDE>(std::vector<int>{ 0, 1 }), json::object(), json::object() } },
            { "XSPODE", { make<bayesnet::XSpode>(1), { { "parent", 1 } }, { { "parent", 3 } } } },
            { "XSP2DE", { make<bayesnet::XSp2de>(0, 1), { { "parent1", 0 }, { "parent2", 1 }, { "joint_parents", true } },
                { { "parent1", 2 }, { "parent2", 3 }, { "joint_parents", false } } } },
            { "TANLd", { make<bayesnet::TANLd>(), merged(LD_DEFAULTS, { { "parent", -1 } }), merged(ldChanged, { { "parent", 2 } }) } },
            { "KDBLd", { make<bayesnet::KDBLd>(2), merged(LD_DEFAULTS, { { "k", 2 }, { "theta", 0.03 } }),
                merged(ldChanged, { { "k", 3 }, { "theta", 0.1 } }) } },
            { "SPODELd", { make<bayesnet::SPODELd>(1), merged(LD_DEFAULTS, { { "parent", 1 } }), merged(ldChanged, { { "parent", 3 } }) } },
            { "AODE", { make<bayesnet::AODE>(), { { "predict_voting", false } }, { { "predict_voting", true } } } },
            { "A2DE", { make<bayesnet::A2DE>(), { { "predict_voting", false } }, { { "predict_voting", true } } } },
            { "AODELd", { make<bayesnet::AODELd>(), LD_DEFAULTS, ldChanged } },
            { "BoostAODE", { make<bayesnet::BoostAODE>(), BOOST_DEFAULTS, boostSelect } },
            { "BoostA2DE", { make<bayesnet::BoostA2DE>(), BOOST_DEFAULTS, boostSelect } },
            { "XBAODE", { make<bayesnet::XBAODE>(), BOOST_DEFAULTS, boostSelect } },
            { "XBA2DE", { make<bayesnet::XBA2DE>(), xba2de, merged(boostChanged, { { "beta", 0.5 }, { "max_memory_gb", 2.5 } }) } },
            { "XA1DE", { make<bayesnet::XA1DE>(), { { "min_frequency", 1 } }, { { "min_frequency", 30 } } } },
            { "XA2DE", { make<bayesnet::XA2DE>(),
                { { "joint_parents", true }, { "max_memory_gb", 0.0 }, { "aggregation", "joint" }, { "min_frequency", 1 } },
                { { "joint_parents", false }, { "max_memory_gb", 1.5 }, { "aggregation", "posterior" }, { "min_frequency", 0 } } } },
        };
    }
}

TEST_CASE("The hyperparameters by default of every classifier", "[Hyperparameters]")
{
    for (const auto& [name, model] : models()) {
        INFO("Classifier " << name);
        auto clf = model.create();
        REQUIRE(clf->getHyperparameters() == model.defaults);
        // It is an object, also when the classifier has no hyperparameters
        REQUIRE(clf->getHyperparameters().is_object());
    }
}

TEST_CASE("Every hyperparameter reported is one that the classifier takes", "[Hyperparameters]")
{
    for (const auto& [name, model] : models()) {
        INFO("Classifier " << name);
        auto clf = model.create();
        auto valid = clf->getValidHyperparameters();
        // By default and with every value changed
        for (const auto& hyperparameters : { json::object(), model.changed }) {
            clf->setHyperparameters(hyperparameters);
            auto reported = clf->getHyperparameters();
            for (const auto& item : reported.items()) {
                INFO("Hyperparameter " << item.key());
                REQUIRE(std::find(valid.begin(), valid.end(), item.key()) != valid.end());
            }
            // And every valid one is reported, but for the two that may have no value
            for (const auto& key : valid) {
                if (key == "seed" || key == "select_features") continue;
                INFO("Hyperparameter " << key);
                REQUIRE(reported.contains(key));
            }
        }
    }
}

TEST_CASE("What is set is what is reported, over the defaults", "[Hyperparameters]")
{
    for (const auto& [name, model] : models()) {
        INFO("Classifier " << name);
        auto clf = model.create();
        clf->setHyperparameters(model.changed);
        REQUIRE(clf->getHyperparameters() == merged(model.defaults, model.changed));
        // The empty object changes nothing, but in AODELd, where a call
        // replaces what the one before gave
        clf->setHyperparameters(json::object());
        REQUIRE(clf->getHyperparameters() == (name == "AODELd" ? model.defaults : merged(model.defaults, model.changed)));
    }
}

TEST_CASE("What is reported can be set in another object, which reports the same", "[Hyperparameters]")
{
    for (const auto& [name, model] : models()) {
        INFO("Classifier " << name);
        for (const auto& hyperparameters : { json::object(), model.changed }) {
            auto clf = model.create();
            clf->setHyperparameters(hyperparameters);
            auto reported = clf->getHyperparameters();
            auto other = model.create();
            REQUIRE_NOTHROW(other->setHyperparameters(reported));
            REQUIRE(other->getHyperparameters() == reported);
            // Also through the text of the JSON, as it is stored in a file
            auto again = model.create();
            again->setHyperparameters(json::parse(reported.dump()));
            REQUIRE(again->getHyperparameters() == reported);
        }
    }
}

TEST_CASE("The seed and select_features are reported only when they have a value", "[Hyperparameters]")
{
    auto clf = bayesnet::BoostAODE();
    REQUIRE_FALSE(clf.getHyperparameters().contains("seed"));
    REQUIRE_FALSE(clf.getHyperparameters().contains("select_features"));
    clf.setHyperparameters({ { "order", "rand" }, { "seed", 0 } });
    REQUIRE(clf.getHyperparameters()["order"] == "rand");
    REQUIRE(clf.getHyperparameters()["seed"] == 0);
    // To leave "rand" is to leave its seed
    clf.setHyperparameters({ { "order", "asc" } });
    REQUIRE(clf.getHyperparameters()["order"] == "asc");
    REQUIRE_FALSE(clf.getHyperparameters().contains("seed"));
    clf.setHyperparameters({ { "select_features", "CFS" } });
    REQUIRE(clf.getHyperparameters()["select_features"] == "CFS");
    // A call that is rejected changes neither the order nor the seed
    auto before = clf.getHyperparameters();
    REQUIRE_THROWS_AS(clf.setHyperparameters({ { "order", "rand" } }), std::invalid_argument);
    REQUIRE(clf.getHyperparameters() == before);
}

TEST_CASE("XBA2DE does not report the hyperparameters of Boost it does not take", "[Hyperparameters]")
{
    auto clf = bayesnet::XBA2DE();
    auto reported = clf.getHyperparameters();
    for (const auto& fixed : { "select_features", "threshold", "bisection", "block_update", "alpha_block" }) {
        INFO("Hyperparameter " << fixed);
        REQUIRE_FALSE(reported.contains(fixed));
    }
    REQUIRE(reported["beta"] == 1.0);
    REQUIRE(reported["max_memory_gb"] == 0.0);
}

TEST_CASE("A float hyperparameter is reported with its shortest decimal form", "[Hyperparameters]")
{
    REQUIRE(bayesnet::jsonFloat(0.03f) == 0.03);
    REQUIRE(bayesnet::jsonFloat(0.1f) == 0.1);
    REQUIRE(bayesnet::jsonFloat(0.0f) == 0.0);
    REQUIRE(bayesnet::jsonFloat(-2.5f) == -2.5);
    REQUIRE(bayesnet::jsonFloat(1.0f / 3.0f) == 0.33333334);
    // Whatever the float, the double gives it back
    for (float value : { 0.03f, 0.1f, 1.0f / 3.0f, 123456.789f, 1e-20f, 3.4e38f }) {
        REQUIRE(static_cast<float>(bayesnet::jsonFloat(value)) == value);
    }
    auto clf = bayesnet::KDB(2);
    REQUIRE(clf.getHyperparameters().dump() == R"({"k":2,"theta":0.03})");
}

TEST_CASE("The fit does not change the hyperparameters", "[Hyperparameters]")
{
    auto raw = RawDatasets("iris", true);
    const std::map<std::string, json> cases = {
        { "TAN", json::object() },
        { "KDB", { { "k", 3 } } },
        { "AODE", json::object() },
        { "BoostAODE", { { "order", "rand" }, { "seed", 3 } } },
        { "XBA2DE", { { "beta", 0.5 } } },
        { "XA1DE", { { "min_frequency", 0 } } },
        { "XA2DE", { { "aggregation", "posterior" } } },
    };
    auto all = models();
    for (const auto& [name, hyperparameters] : cases) {
        INFO("Classifier " << name);
        auto clf = all.at(name).create();
        clf->setHyperparameters(hyperparameters);
        auto before = clf->getHyperparameters();
        clf->fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
        REQUIRE(clf->getHyperparameters() == before);
        // And it can still be asked through a const reference
        const bayesnet::BaseClassifier& fitted = *clf;
        REQUIRE(fitted.getHyperparameters() == before);
    }
}

TEST_CASE("AODELd reports the defaults of the local discretization and what it was given", "[Hyperparameters]")
{
    auto clf = bayesnet::AODELd();
    REQUIRE(clf.getHyperparameters() == LD_DEFAULTS);
    clf.setHyperparameters({ { "ld_algorithm", "BINU" }, { "max_iterations", 5 } });
    auto expected = LD_DEFAULTS;
    expected["ld_algorithm"] = "BINU";
    expected["max_iterations"] = 5;
    REQUIRE(clf.getHyperparameters() == expected);
    // A call replaces what the one before gave
    clf.setHyperparameters({ { "mdlp_max_depth", 4 } });
    expected = LD_DEFAULTS;
    expected["mdlp_max_depth"] = 4;
    REQUIRE(clf.getHyperparameters() == expected);
}

TEST_CASE("A classifier written outside the library answers the empty object", "[Hyperparameters]")
{
    // SPnDE has no hyperparameters and does not define getHyperparameters:
    // it answers with the one of BaseClassifier
    auto clf = bayesnet::SPnDE({ 0, 1 });
    REQUIRE(clf.getHyperparameters() == json::object());
    REQUIRE(clf.getHyperparameters().dump() == "{}");
}
