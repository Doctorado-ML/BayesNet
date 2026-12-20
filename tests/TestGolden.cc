// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

// Numerical regression net for the 2.0.0 development.
//
// Every model is fitted on the datasets of tests/data and what it lets an
// outsider observe (hits, predictions, probabilities, size counters, graph,
// notes and status) is compared with reference values generated with BayesNet
// 1.5.1 and stored in tests/data/golden/. The net does not say that a value is
// right, only that it has not changed. See tests/README.md.
//
// The reference files are written with
//
//   make golden      (GOLDEN_GENERATE=1 ./TestBayesNet "[Golden]")
//
// and they are regenerated only when a change of behaviour is intended, in a
// commit of its own that says why.

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <nlohmann/json.hpp>
#include "TestUtils.h"
#include "bayesnet/config.h"
#include "bayesnet/classifiers/TAN.h"
#include "bayesnet/classifiers/TANLd.h"
#include "bayesnet/classifiers/KDB.h"
#include "bayesnet/classifiers/KDBLd.h"
#include "bayesnet/classifiers/SPODE.h"
#include "bayesnet/classifiers/SPODELd.h"
#include "bayesnet/classifiers/SPnDE.h"
#include "bayesnet/classifiers/XSPODE.h"
#include "bayesnet/classifiers/XSP2DE.h"
#include "bayesnet/ensembles/AODE.h"
#include "bayesnet/ensembles/AODELd.h"
#include "bayesnet/ensembles/A2DE.h"
#include "bayesnet/ensembles/BoostAODE.h"
#include "bayesnet/ensembles/BoostA2DE.h"
#include "bayesnet/ensembles/XA1DE.h"
#include "bayesnet/ensembles/XA2DE.h"
#include "bayesnet/ensembles/XBAODE.h"
#include "bayesnet/ensembles/XBA2DE.h"

using json = nlohmann::json;

namespace {

    const int N_PREDICTIONS = 20; // predictions stored in clear per dataset
    const int N_PROBA_ROWS = 10;  // predict_proba rows stored per dataset
    // The probabilities are stored with all their digits. A double result has to
    // match to 1e-9 and a float32 one (the Network based ensembles vote in
    // float32) to 1e-6: enough room for the last bits to move between CPUs and
    // far below what any change in the estimates would produce.
    const double TOLERANCE_DOUBLE = 1e-9;
    const double TOLERANCE_FLOAT = 1e-6;

    // The reference is generated on Linux x86-64. Another platform is checked
    // against the same values, except for the entries listed in its own file
    // golden_<model>.<platform>.json, which holds only what differs there.
    const std::string REFERENCE_PLATFORM = "linux-x86_64";

    std::string platform()
    {
#if defined(__linux__)
        std::string os = "linux";
#elif defined(__APPLE__)
        std::string os = "darwin";
#else
        std::string os = "other";
#endif
#if defined(__x86_64__) || defined(_M_X64)
        std::string arch = "x86_64";
#elif defined(__aarch64__) || defined(__arm64__)
        std::string arch = "arm64";
#else
        std::string arch = "other";
#endif
        return os + "-" + arch;
    }
    std::string golden_dir()
    {
        return std::string(data_path.begin(), data_path.end()) + "golden/";
    }
    std::string reference_file(const std::string& model)
    {
        return golden_dir() + "golden_" + model + ".json";
    }
    std::string platform_file(const std::string& model)
    {
        return golden_dir() + "golden_" + model + "." + platform() + ".json";
    }
    bool generate_mode()
    {
        return std::getenv("GOLDEN_GENERATE") != nullptr;
    }
    // GOLDEN_MODEL=<model> limits the run to one model, to regenerate only the
    // one whose change is intended.
    bool selected(const std::string& model)
    {
        const char* only = std::getenv("GOLDEN_MODEL");
        return only == nullptr || model == only;
    }
    bool on_reference_platform()
    {
        return platform() == REFERENCE_PLATFORM;
    }

    // FNV-1a, 64 bits. Not std::hash: it has to give the same value with any
    // standard library.
    class Fnv1a {
    public:
        void add(const std::string& text)
        {
            for (unsigned char c : text) {
                add_byte(c);
            }
            add_byte(0xff); // separator, so {"ab","c"} and {"a","bc"} differ
        }
        void add(int32_t value)
        {
            auto v = static_cast<uint32_t>(value);
            for (int i = 0; i < 4; ++i) {
                add_byte(static_cast<unsigned char>(v >> (8 * i)));
            }
        }
        std::string hex() const
        {
            std::ostringstream oss;
            oss << std::hex << std::setw(16) << std::setfill('0') << hash;
            return oss.str();
        }
    private:
        void add_byte(unsigned char byte)
        {
            hash ^= byte;
            hash *= 1099511628211ULL;
        }
        uint64_t hash = 14695981039346656037ULL;
    };

    struct GoldenModel {
        std::function<std::unique_ptr<bayesnet::BaseClassifier>()> make;
        bool continuous;                   // fitted with continuous data (Ld models)
        std::vector<std::string> datasets; // datasets of the default case
    };

    // Datasets of each model. The six light ones are for every model. The three
    // heavy ones (spambase, 57 features; mfeat-factors, 216 features; letter,
    // 20,000 samples and 26 classes) are added where one fit and its predictions
    // take seconds in a Debug build; elsewhere they take minutes (AODE and
    // BoostA2DE on spambase, more than five) and the suite could not be run on
    // every change. kdd_JapaneseVowels is not used: its class is not the last
    // attribute, so RawDatasets takes a continuous one as the class.
    const std::vector<std::string> LIGHT = { "iris", "glass", "ecoli", "diabetes", "heart-statlog", "liver-disorders" };
    std::vector<std::string> with(std::vector<std::string> base, const std::vector<std::string>& extra)
    {
        base.insert(base.end(), extra.begin(), extra.end());
        return base;
    }
    const std::vector<std::string> ALL = with(LIGHT, { "spambase", "mfeat-factors", "letter" });
    const std::vector<std::string> SPAM = with(LIGHT, { "spambase" });

    const std::vector<std::string>& model_names()
    {
        static const std::vector<std::string> names{
            "TAN", "KDB", "SPODE", "SPnDE", "XSPODE", "XSP2DE",
            "AODE", "A2DE", "XA1DE", "XA2DE",
            "BoostAODE", "BoostA2DE", "XBAODE", "XBA2DE",
            "TANLd", "KDBLd", "SPODELd", "AODELd" };
        return names;
    }
    const std::map<std::string, GoldenModel>& golden_models()
    {
        static const std::map<std::string, GoldenModel> models{
            {"TAN",       {[]() { return std::make_unique<bayesnet::TAN>(); }, false, SPAM}},
            {"KDB",       {[]() { return std::make_unique<bayesnet::KDB>(2); }, false, SPAM}},
            {"SPODE",     {[]() { return std::make_unique<bayesnet::SPODE>(1); }, false, SPAM}},
            {"SPnDE",     {[]() { return std::make_unique<bayesnet::SPnDE>(std::vector<int>{0, 1}); }, false, SPAM}},
            {"XSPODE",    {[]() { return std::make_unique<bayesnet::XSpode>(1); }, false, ALL}},
            {"XSP2DE",    {[]() { return std::make_unique<bayesnet::XSp2de>(0, 1); }, false, ALL}},
            {"AODE",      {[]() { return std::make_unique<bayesnet::AODE>(); }, false, LIGHT}},
            {"A2DE",      {[]() { return std::make_unique<bayesnet::A2DE>(); }, false, LIGHT}},
            {"XA1DE",     {[]() { return std::make_unique<bayesnet::XA1DE>(); }, false, with(SPAM, { "mfeat-factors" })}},
            {"XA2DE",     {[]() { return std::make_unique<bayesnet::XA2DE>(); }, false, SPAM}},
            {"BoostAODE", {[]() { return std::make_unique<bayesnet::BoostAODE>(); }, false, LIGHT}},
            {"BoostA2DE", {[]() { return std::make_unique<bayesnet::BoostA2DE>(); }, false, LIGHT}},
            {"XBAODE",    {[]() { return std::make_unique<bayesnet::XBAODE>(); }, false, with(SPAM, { "letter" })}},
            {"XBA2DE",    {[]() { return std::make_unique<bayesnet::XBA2DE>(); }, false, LIGHT}},
            {"TANLd",     {[]() { return std::make_unique<bayesnet::TANLd>(); }, true, LIGHT}},
            {"KDBLd",     {[]() { return std::make_unique<bayesnet::KDBLd>(2); }, true, LIGHT}},
            {"SPODELd",   {[]() { return std::make_unique<bayesnet::SPODELd>(1); }, true, LIGHT}},
            {"AODELd",    {[]() { return std::make_unique<bayesnet::AODELd>(); }, true, LIGHT}},
        };
        return models;
    }

    // Fit the classifier and keep everything it lets an outsider observe
    json capture(bayesnet::BaseClassifier& clf, RawDatasets& raw, const std::string& label)
    {
        const auto start = std::chrono::steady_clock::now();
        json entry;
        clf.fit(raw.Xt, raw.yt, raw.features, raw.className, raw.states, raw.smoothing);
        auto y_pred = clf.predict(raw.Xt).to(torch::kInt32).contiguous();
        auto y_true = raw.yt.to(torch::kInt32).contiguous();
        const int64_t n = y_pred.size(0);
        const int32_t* pred = y_pred.data_ptr<int32_t>();
        const int32_t* truth = y_true.data_ptr<int32_t>();
        Fnv1a predictions_hash;
        int hits = 0;
        auto predictions = json::array();
        for (int64_t i = 0; i < n; ++i) {
            predictions_hash.add(pred[i]);
            hits += pred[i] == truth[i] ? 1 : 0;
            if (i < N_PREDICTIONS) {
                predictions.push_back(pred[i]);
            }
        }
        entry["samples"] = n;
        entry["hits"] = hits; // an integer: the score is hits / samples
        entry["predict"] = predictions;
        entry["predict_hash"] = predictions_hash.hex();
        auto y_proba = clf.predict_proba(raw.Xt);
        entry["proba_float32"] = y_proba.dtype() == torch::kFloat32;
        y_proba = y_proba.to(torch::kDouble);
        auto proba = json::array();
        for (int64_t i = 0; i < std::min<int64_t>(N_PROBA_ROWS, y_proba.size(0)); ++i) {
            auto row = json::array();
            for (int64_t j = 0; j < y_proba.size(1); ++j) {
                row.push_back(y_proba[i][j].item<double>());
            }
            proba.push_back(row);
        }
        entry["predict_proba"] = proba;
        entry["nodes"] = clf.getNumberOfNodes();
        entry["edges"] = clf.getNumberOfEdges();
        entry["states"] = clf.getNumberOfStates();
        entry["class_states"] = clf.getClassNumStates();
        entry["notes"] = clf.getNotes();
        entry["status"] = static_cast<int>(clf.getStatus());
        // The graph names every edge of every model: its hash pins the structure
        Fnv1a graph_hash;
        for (const auto& line : clf.graph("golden")) {
            graph_hash.add(line);
        }
        entry["graph_hash"] = graph_hash.hex();
        if (std::getenv("GOLDEN_TIMING") != nullptr) {
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
            std::cerr << "[golden] " << label << ": " << std::fixed << std::setprecision(2) << elapsed.count() << " s" << std::endl;
        }
        return entry;
    }

    // Empty if the two entries match; otherwise, what differs first
    std::string difference(const json& expected, const json& actual)
    {
        for (const std::string key : { "samples", "nodes", "edges", "states", "class_states", "status", "notes",
            "graph_hash", "hits", "predict", "predict_hash", "proba_float32" }) {
            if (actual.at(key) != expected.at(key)) {
                return key + ": expected " + expected.at(key).dump() + ", got " + actual.at(key).dump();
            }
        }
        const double tolerance = expected.at("proba_float32").get<bool>() ? TOLERANCE_FLOAT : TOLERANCE_DOUBLE;
        const auto& e = expected.at("predict_proba");
        const auto& a = actual.at("predict_proba");
        if (a.size() != e.size()) {
            return "predict_proba: different number of rows";
        }
        for (size_t i = 0; i < e.size(); ++i) {
            if (a[i].size() != e[i].size()) {
                return "predict_proba: different number of classes";
            }
            for (size_t j = 0; j < e[i].size(); ++j) {
                const double ev = e[i][j].get<double>();
                const double av = a[i][j].get<double>();
                if (!(std::abs(av - ev) <= tolerance)) {
                    std::ostringstream oss;
                    oss << std::setprecision(17) << "predict_proba[" << i << "][" << j << "]: expected " << ev
                        << ", got " << av << " (difference " << std::abs(av - ev) << ")";
                    return oss.str();
                }
            }
        }
        return "";
    }

    json load_json(const std::string& file_name)
    {
        std::ifstream file(file_name);
        if (!file.is_open()) {
            return json();
        }
        return json::parse(file);
    }
    void save_json(const std::string& file_name, const json& content)
    {
        std::filesystem::create_directories(golden_dir());
        std::ofstream file(file_name);
        file << content.dump(1) << std::endl;
    }

    // What a section ("datasets" or "variants") of a model must give on this
    // platform: the reference, with the entries of the platform file on top.
    json expected_section(const std::string& model, const std::string& section)
    {
        auto reference = load_json(reference_file(model));
        if (reference.is_null()) {
            FAIL("Golden file not found: " << reference_file(model) << ". Generate it with make golden");
        }
        json expected = reference.value(section, json::object());
        auto own = load_json(platform_file(model));
        if (!own.is_null() && own.contains(section)) {
            for (const auto& [key, value] : own.at(section).items()) {
                expected[key] = value;
            }
        }
        return expected;
    }

    // Write a section. On the reference platform, the whole of it. On any other
    // one, only the entries that differ from the reference, so that the platform
    // file is the list of known differences.
    void save_section(const std::string& model, const std::string& section, const json& results)
    {
        if (on_reference_platform()) {
            auto full = load_json(reference_file(model));
            if (full.is_null()) {
                full = json::object();
            }
            full["model"] = model;
            full["generated_with"] = std::string(project_version.begin(), project_version.end());
            full["platform"] = platform();
            full[section] = results;
            save_json(reference_file(model), full);
            return;
        }
        auto reference = load_json(reference_file(model));
        if (reference.is_null()) {
            FAIL("Generate the reference on " << REFERENCE_PLATFORM << " first: " << reference_file(model));
        }
        json differing = json::object();
        for (const auto& [key, value] : results.items()) {
            if (!reference.contains(section) || !reference.at(section).contains(key)
                || !difference(reference.at(section).at(key), value).empty()) {
                differing[key] = value;
            }
        }
        auto own = load_json(platform_file(model));
        if (own.is_null()) {
            own = json::object();
        }
        own.erase(section);
        if (!differing.empty()) {
            own["model"] = model;
            own["generated_with"] = std::string(project_version.begin(), project_version.end());
            own["platform"] = platform();
            own[section] = differing;
        }
        if (own.contains("datasets") || own.contains("variants")) {
            save_json(platform_file(model), own);
        } else {
            std::filesystem::remove(platform_file(model));
        }
    }

    void check(const json& expected, const std::string& key, const json& actual)
    {
        if (!expected.contains(key)) {
            FAIL("No golden entry for " << key << ". Generate it with make golden");
        }
        auto diff = difference(expected.at(key), actual);
        INFO(diff);
        REQUIRE(diff.empty());
    }
}

TEST_CASE("Golden regression with default hyperparameters", "[Golden]")
{
    auto name = GENERATE(from_range(model_names()));
    if (!selected(name)) {
        SKIP("Not selected by GOLDEN_MODEL");
    }
    const auto& model = golden_models().at(name);
    json expected;
    if (!generate_mode()) {
        expected = expected_section(name, "datasets");
    }
    json results = json::object();
    for (const auto& dataset : model.datasets) {
        INFO("Model: " << name << " Dataset: " << dataset);
        auto raw = RawDatasets(dataset, !model.continuous);
        auto clf = model.make();
        auto entry = capture(*clf, raw, name + " " + dataset);
        if (generate_mode()) {
            results[dataset] = entry;
        } else {
            check(expected, dataset, entry);
        }
    }
    if (generate_mode()) {
        save_section(name, "datasets", results);
        SUCCEED("Golden file generated for " << name);
    }
}

// XA2DE adds up joints since 2.0.0 (line R2 of the register of intended
// numerical changes), with the frequency limit of Weka. With aggregation =
// "posterior" and min_frequency = 0 it has to give what 1.5.1 gave: the values of golden_XA2DE.json as they were before that change, kept
// in v151_XA2DE.json. That file is not regenerated.
TEST_CASE("Golden: XA2DE with the posterior aggregation gives the values of 1.5.1", "[Golden]")
{
    if (generate_mode() || !selected("XA2DE")) {
        SKIP("Nothing to generate: the values of 1.5.1 are fixed");
    }
    const auto frozen = load_json(golden_dir() + "v151_XA2DE.json");
    REQUIRE_FALSE(frozen.is_null());
    const auto& model = golden_models().at("XA2DE");
    for (const auto& dataset : model.datasets) {
        INFO("Dataset: " << dataset);
        auto raw = RawDatasets(dataset, true);
        auto clf = model.make();
        clf->setHyperparameters({ {"aggregation", "posterior"}, {"min_frequency", 0} });
        check(frozen.at("datasets"), dataset, capture(*clf, raw, "XA2DE posterior " + dataset));
    }
    auto raw = RawDatasets("glass", true);
    auto clf = model.make();
    clf->setHyperparameters({ {"aggregation", "posterior"}, {"min_frequency", 0}, {"joint_parents", true} });
    check(frozen.at("variants"), "joint_parents", capture(*clf, raw, "XA2DE posterior glass joint_parents"));
}

TEST_CASE("Golden regression of the boosting hyperparameters", "[Golden]")
{
    // The AODE family uses diabetes (8 features) and the A2DE family glass
    // (9 features and fewer samples), to keep the time reasonable.
    std::string name = GENERATE("BoostAODE", "XBAODE", "BoostA2DE", "XBA2DE");
    if (!selected(name)) {
        SKIP("Not selected by GOLDEN_MODEL");
    }
    const std::string dataset = (name == "BoostAODE" || name == "XBAODE") ? "diabetes" : "glass";
    const std::vector<std::pair<std::string, json>> variants = {
        {"select_cfs", {{"select_features", "CFS"}}},
        {"select_iwss", {{"select_features", "IWSS"}, {"threshold", 0.5}}},
        {"select_fcbf", {{"select_features", "FCBF"}, {"threshold", 1e-7}}},
        {"block_update", {{"block_update", true}}},
        {"alpha_block", {{"alpha_block", true}}},
        {"weightless", {{"weightless", true}}},
        {"convergence_off", {{"convergence", false}}},
        {"convergence_best", {{"convergence_best", true}}},
        {"no_bisection", {{"bisection", false}}},
        {"order_asc", {{"order", "asc"}}},
        {"order_rand", {{"order", "rand"}, {"seed", 1}}},
        {"predict_voting", {{"predict_voting", true}}},
        {"samme", {{"adaboost", "SAMME"}}},
        {"weight_update_adaboost", {{"weight_update", "AdaBoost"}}},
        {"beta_half", {{"beta", 0.5}}},
    };
    json expected;
    if (!generate_mode()) {
        expected = expected_section(name, "variants");
    }
    json results = json::object();
    for (const auto& [variant_name, hyperparameters] : variants) {
        // XBA2DE fixes five of these knobs and rejects them; beta is only its own
        const bool fixed_in_xba2de = hyperparameters.contains("select_features") || hyperparameters.contains("bisection")
            || hyperparameters.contains("block_update") || hyperparameters.contains("alpha_block");
        if ((name == "XBA2DE" && fixed_in_xba2de) || (name != "XBA2DE" && hyperparameters.contains("beta"))) {
            continue;
        }
        INFO("Model: " << name << " Dataset: " << dataset << " Variant: " << variant_name);
        auto raw = RawDatasets(dataset, true);
        auto clf = golden_models().at(name).make();
        clf->setHyperparameters(hyperparameters);
        auto entry = capture(*clf, raw, name + " " + dataset + " " + variant_name);
        entry["hyperparameters"] = hyperparameters;
        entry["dataset"] = dataset;
        if (generate_mode()) {
            results[variant_name] = entry;
        } else {
            check(expected, variant_name, entry);
        }
    }
    if (generate_mode()) {
        save_section(name, "variants", results);
        SUCCEED("Golden variants generated for " << name);
    }
}

TEST_CASE("Golden regression of other hyperparameters", "[Golden]")
{
    struct Variant {
        std::string model;
        std::string name;
        std::string dataset;
        json hyperparameters;
    };
    const std::vector<Variant> variants = {
        {"KDB", "k3_theta", "glass", {{"k", 3}, {"theta", 0.1}}},
        {"TAN", "parent_0", "glass", {{"parent", 0}}},
        {"AODE", "predict_voting", "glass", {{"predict_voting", true}}},
        {"A2DE", "predict_voting", "glass", {{"predict_voting", true}}},
        {"XSP2DE", "joint_parents", "glass", {{"joint_parents", true}}},
        {"XA2DE", "joint_parents", "glass", {{"joint_parents", true}}},
    };
    std::map<std::string, json> results;
    for (const auto& variant : variants) {
        if (!selected(variant.model)) {
            continue;
        }
        INFO("Model: " << variant.model << " Dataset: " << variant.dataset << " Variant: " << variant.name);
        auto raw = RawDatasets(variant.dataset, true);
        auto clf = golden_models().at(variant.model).make();
        clf->setHyperparameters(variant.hyperparameters);
        auto entry = capture(*clf, raw, variant.model + " " + variant.dataset + " " + variant.name);
        entry["hyperparameters"] = variant.hyperparameters;
        entry["dataset"] = variant.dataset;
        if (generate_mode()) {
            results[variant.model][variant.name] = entry;
        } else {
            check(expected_section(variant.model, "variants"), variant.name, entry);
        }
    }
    if (generate_mode()) {
        for (const auto& [model, section] : results) {
            save_section(model, "variants", section);
        }
        SUCCEED("Golden variants generated");
    }
}
