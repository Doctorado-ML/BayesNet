// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************
// The fingerprint of the training data (bayesnet/utils/Fingerprint.h): FNV-1a
// of 64 bits over the dimensions, X and y. The expected values of this file
// were computed with another implementation (Python, struct.pack and the two
// constants of FNV-1a), so they are the same on every platform or the test
// fails there.

#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
#include <torch/torch.h>
#include "bayesnet/utils/Fingerprint.h"
#include "TestUtils.h"

namespace {
    struct Part {
        std::vector<std::vector<int>> X; // one vector per feature
        std::vector<int> y;
    };
    // A discretized fold of tests/data/weka: one string per feature, a
    // character per instance
    Part load_part(const std::string& dataset, const std::string& part)
    {
        std::ifstream file(std::string(data_path.begin(), data_path.end()) + "weka/" + dataset + ".json");
        REQUIRE(file.is_open());
        const auto fold = nlohmann::json::parse(file);
        Part result;
        for (const auto& feature : fold.at(part).at("X")) {
            const auto text = feature.get<std::string>();
            result.X.emplace_back();
            for (char c : text) result.X.back().push_back(c - '0');
        }
        for (char c : fold.at(part).at("y").get<std::string>()) result.y.push_back(c - '0');
        return result;
    }
    // The tensor that a classifier keeps: a row per feature and the class last
    torch::Tensor as_dataset(const Part& part, torch::Dtype dtype)
    {
        const int64_t n = part.X.size(), m = part.y.size();
        auto dataset = torch::zeros({ n + 1, m }, dtype);
        for (int64_t f = 0; f < n; ++f) {
            for (int64_t i = 0; i < m; ++i) dataset[f][i] = part.X[f][i];
        }
        for (int64_t i = 0; i < m; ++i) dataset[n][i] = part.y[i];
        return dataset;
    }
}

TEST_CASE("Fingerprint: by hand", "[Fingerprint]")
{
    // 2 features and 3 instances: the bytes hashed are n = 2 and m = 3 as
    // integers of 64 bits, then every value of X, feature by feature, and
    // every value of y as integers of 32 bits, all of them little endian
    const std::vector<std::vector<int>> X = { {0, 1, 1}, {2, 0, 1} };
    const std::vector<int> y = { 0, 1, 1 };
    REQUIRE(bayesnet::fingerprint(X, y) == 0x621db45de47455c7ULL);
    // The same values with another shape: 3 features and 2 instances
    REQUIRE(bayesnet::fingerprint({ {0, 1}, {1, 2}, {0, 1} }, { 0, 1 }) == 0xf61ad823502a9ab6ULL);
    // A label changes
    REQUIRE(bayesnet::fingerprint(X, { 0, 1, 0 }) == 0xc22308558e3e9936ULL);
    // Nothing: the hash of sixteen zero bytes
    REQUIRE(bayesnet::fingerprint({}, {}) == 0x88201fb960ff6465ULL);
    // The same call, the same value
    REQUIRE(bayesnet::fingerprint(X, y) == bayesnet::fingerprint(X, y));
    // A feature with another number of instances is not a dataset
    REQUIRE_THROWS_AS(bayesnet::fingerprint({ {0, 1, 1}, {2, 0} }, y), std::invalid_argument);
}
TEST_CASE("Fingerprint: the saved folds give the same value on every platform", "[Fingerprint]")
{
    struct Expected {
        std::string dataset, part;
        uint64_t value;
    };
    const std::vector<Expected> expected = {
        { "iris", "train", 0xdd2813357a6dabafULL }, { "iris", "test", 0xf2080d38315977bdULL },
        { "glass", "train", 0x2d3301a2273f21d6ULL }, { "glass", "test", 0x48bfb276b5cd00d3ULL },
        { "spambase", "train", 0x01a6c6de1505d491ULL }, { "spambase", "test", 0x3197e84edab869e5ULL },
    };
    for (const auto& e : expected) {
        INFO(e.dataset << " " << e.part);
        const auto part = load_part(e.dataset, e.part);
        REQUIRE(bayesnet::fingerprint(part.X, part.y) == e.value);
        // The tensor of a classifier gives the same value, whatever its type
        REQUIRE(bayesnet::fingerprint(as_dataset(part, torch::kInt32)) == e.value);
        REQUIRE(bayesnet::fingerprint(as_dataset(part, torch::kInt64)) == e.value);
    }
}
TEST_CASE("Fingerprint: any change in the data changes it", "[Fingerprint]")
{
    const auto train = load_part("glass", "train");
    const uint64_t original = bayesnet::fingerprint(train.X, train.y);
    SECTION("One value of one instance")
    {
        for (size_t f = 0; f < train.X.size(); ++f) {
            auto X = train.X;
            X[f][17] = X[f][17] == 0 ? 1 : 0;
            REQUIRE(bayesnet::fingerprint(X, train.y) != original);
        }
    }
    SECTION("One label")
    {
        auto y = train.y;
        y[3] = y[3] == 0 ? 1 : 0;
        REQUIRE(bayesnet::fingerprint(train.X, y) != original);
    }
    SECTION("Two instances swap places")
    {
        // The data is the same and the order is not: the permutation is not
        // the same either
        auto X = train.X;
        auto y = train.y;
        size_t other = 1;
        while (y[other] == y[0]) other++;
        for (auto& feature : X) std::swap(feature[0], feature[other]);
        std::swap(y[0], y[other]);
        REQUIRE(bayesnet::fingerprint(X, y) != original);
    }
    SECTION("One instance less")
    {
        auto X = train.X;
        auto y = train.y;
        for (auto& feature : X) feature.pop_back();
        y.pop_back();
        REQUIRE(bayesnet::fingerprint(X, y) != original);
    }
    SECTION("Two folds of a dataset")
    {
        const auto test = load_part("glass", "test");
        REQUIRE(bayesnet::fingerprint(test.X, test.y) != original);
    }
    SECTION("A tensor that is not a view of the whole data")
    {
        // A slice of the dataset is hashed as what it holds
        auto dataset = as_dataset(train, torch::kInt32);
        auto fewer = dataset.slice(1, 0, dataset.size(1) - 1);
        auto X = train.X;
        auto y = train.y;
        for (auto& feature : X) feature.pop_back();
        y.pop_back();
        REQUIRE(bayesnet::fingerprint(fewer) == bayesnet::fingerprint(X, y));
    }
    SECTION("What is not a dataset of integers is rejected")
    {
        REQUIRE_THROWS_AS(bayesnet::fingerprint(torch::zeros({ 5 }, torch::kInt32)), std::invalid_argument);
        REQUIRE_THROWS_AS(bayesnet::fingerprint(torch::zeros({ 3, 5 }, torch::kFloat32)), std::invalid_argument);
        REQUIRE_THROWS_AS(bayesnet::fingerprint(torch::zeros({ 0, 5 }, torch::kInt32)), std::invalid_argument);
    }
}
