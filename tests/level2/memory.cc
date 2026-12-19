// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************
// Test M of the 2.0.0 development (step 3.5): the memory that the A2DE engine
// estimates before fitting, against the resident memory of the process.
//
//   memory <features> <instances> <cardinality> <classes> [threads]
//
// It fits the engine (bayesnet::Xa2de) on synthetic data of that shape and
// prints the estimate of what the engine holds, the growth of the resident
// memory once fitted, and the same for the peak while fitting. The data are
// made before the first measure, so they are not counted.

#include <sys/resource.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#if defined(__APPLE__)
#include <mach/mach.h>
#endif
#include "bayesnet/ensembles/Xa2de.hpp"

namespace {
    // Resident memory of the process, in bytes
    size_t resident()
    {
#if defined(__APPLE__)
        mach_task_basic_info_data_t info;
        mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
        if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) return 0;
        return info.resident_size;
#else
        std::ifstream statm("/proc/self/statm");
        size_t total = 0, pages = 0;
        statm >> total >> pages;
        return pages * static_cast<size_t>(sysconf(_SC_PAGESIZE));
#endif
    }
    // The most it has been, in bytes
    size_t peak()
    {
        struct rusage usage;
        getrusage(RUSAGE_SELF, &usage);
#if defined(__APPLE__)
        return static_cast<size_t>(usage.ru_maxrss);
#else
        return static_cast<size_t>(usage.ru_maxrss) * 1024;
#endif
    }
    double gib(size_t bytes) { return static_cast<double>(bytes) / static_cast<double>(size_t(1) << 30); }
}

int main(int argc, char** argv)
{
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <features> <instances> <cardinality> <classes> [threads]\n", argv[0]);
        return 1;
    }
    const int n = std::atoi(argv[1]), m = std::atoi(argv[2]), cardinality = std::atoi(argv[3]), classes = std::atoi(argv[4]);
    const int threads = argc > 5 ? std::atoi(argv[5]) : 0;
    std::vector<std::vector<int>> X(n, std::vector<int>(m));
    std::vector<int> y(m);
    std::vector<std::string> features;
    std::map<std::string, std::vector<int>> states;
    uint64_t state = 88172645463325252ULL;
    auto next = [&state]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state >> 11;
    };
    for (int t = 0; t < m; ++t) {
        for (int f = 0; f < n; ++f) X[f][t] = static_cast<int>(next() % cardinality);
        y[t] = static_cast<int>(next() % classes);
    }
    std::vector<int> values(cardinality), classValues(classes);
    for (int v = 0; v < cardinality; ++v) values[v] = v;
    for (int c = 0; c < classes; ++c) classValues[c] = c;
    for (int f = 0; f < n; ++f) {
        features.push_back("f" + std::to_string(f));
        states[features.back()] = values;
    }
    states["class"] = classValues;
    const std::vector<int> card(n, cardinality);
    const size_t held = bayesnet::Xa2de::estimateBytes(card, classes, m);
    const size_t fitting = bayesnet::Xa2de::estimateFitBytes(card, classes, m, threads);
    const size_t before = resident();
    bayesnet::Xa2de engine;
    const auto start = std::chrono::steady_clock::now();
    engine.fit(X, y, features, "class", states, bayesnet::Smoothing::additive(), true, threads);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const size_t after = resident(), most = peak();
    const size_t grown = after > before ? after - before : 0;
    const size_t grownPeak = most > before ? most - before : 0;
    std::printf("features %d instances %d cardinality %d classes %d threads %d bits %d fit %.1f s\n", n, m, cardinality, classes, threads, engine.counts().bits(), seconds);
    std::printf("held      estimate %10.4f GiB   bytes() %10.4f GiB   resident %10.4f GiB   estimate/resident %.4f\n", gib(held), gib(engine.bytes()), gib(grown),
        grown ? static_cast<double>(held) / grown : 0.0);
    std::printf("fitting   estimate %10.4f GiB                          peak     %10.4f GiB   estimate/peak     %.4f\n", gib(fitting), gib(grownPeak),
        grownPeak ? static_cast<double>(fitting) / grownPeak : 0.0);
    // The answer of one instance, so that the model is used
    std::vector<int> instance(n, 0);
    std::printf("p(c | 0, ..., 0) first class %.6f\n", engine.predict_proba(instance)[0]);
    return 0;
}
