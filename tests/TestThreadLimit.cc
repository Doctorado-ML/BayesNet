// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************
// The limit of prediction threads (CountingSemaphore) was 95% of
// std::thread::hardware_concurrency(), i.e. of every CPU of the node, whatever
// the CPUs the process was allowed to use. A process given 8 CPUs by Slurm on
// a 384 CPU node split every predict_proba of every base model into chunks of
// 3 or 4 instances and created a thread for each: hundreds of thousands of
// threads per fold in the boosted ensembles, whose fit was 2 to 6 times slower
// for it. The limit now comes from the CPUs the process may run on (the
// affinity mask on Linux) or from BAYESNET_MAX_THREADS.

#include <catch2/catch_test_macros.hpp>
#include <cstdlib>
#include <string>
#include <thread>
#if defined(__linux__)
#include <sched.h>
#endif
#include "bayesnet/utils/CountingSemaphore.h"

namespace {
    // Sets or clears BAYESNET_MAX_THREADS and restores it on destruction.
    class EnvGuard {
    public:
        EnvGuard()
        {
            const char* current = std::getenv(name);
            had_ = current != nullptr;
            if (had_) {
                old_ = current;
            }
        }
        ~EnvGuard()
        {
            if (had_) {
                setenv(name, old_.c_str(), 1);
            } else {
                unsetenv(name);
            }
        }
        void set(const std::string& value) { setenv(name, value.c_str(), 1); }
        void clear() { unsetenv(name); }
    private:
        static constexpr const char* name = "BAYESNET_MAX_THREADS";
        bool had_ = false;
        std::string old_;
    };
    uint defaultLimit()
    {
        return std::max(1u, static_cast<uint>(0.95 * CountingSemaphore::availableCpus()));
    }
}

TEST_CASE("Available CPUs are those of the process", "[Threads]")
{
    auto cpus = CountingSemaphore::availableCpus();
    REQUIRE(cpus >= 1);
    auto node = std::thread::hardware_concurrency();
    if (node > 0) {
        REQUIRE(cpus <= node);
    }
#if defined(__linux__)
    // Leave the process a single CPU, as a cgroup or taskset would.
    cpu_set_t original;
    CPU_ZERO(&original);
    REQUIRE(sched_getaffinity(0, sizeof(original), &original) == 0);
    int first = -1;
    for (int cpu = 0; cpu < CPU_SETSIZE && first < 0; ++cpu) {
        if (CPU_ISSET(cpu, &original)) {
            first = cpu;
        }
    }
    REQUIRE(first >= 0);
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(first, &one);
    REQUIRE(sched_setaffinity(0, sizeof(one), &one) == 0);
    auto restricted = CountingSemaphore::availableCpus();
    EnvGuard env;
    env.clear();
    auto limit = CountingSemaphore::threadLimit();
    REQUIRE(sched_setaffinity(0, sizeof(original), &original) == 0);
    REQUIRE(restricted == 1);
    REQUIRE(limit == 1);
    REQUIRE(CountingSemaphore::availableCpus() == cpus);
#endif
}

TEST_CASE("Thread limit defaults to 95% of the available CPUs", "[Threads]")
{
    EnvGuard env;
    env.clear();
    REQUIRE(CountingSemaphore::threadLimit() == defaultLimit());
    REQUIRE(CountingSemaphore::threadLimit() >= 1);
    REQUIRE(CountingSemaphore::threadLimit() <= CountingSemaphore::availableCpus());
}

TEST_CASE("BAYESNET_MAX_THREADS sets the thread limit", "[Threads]")
{
    EnvGuard env;
    env.set("3");
    REQUIRE(CountingSemaphore::threadLimit() == 3);
    env.set("1");
    REQUIRE(CountingSemaphore::threadLimit() == 1);
    // It may exceed the available CPUs: it is an explicit request.
    env.set("1000");
    REQUIRE(CountingSemaphore::threadLimit() == 1000);
    // Anything that is not a positive integer is ignored.
    for (const auto& value : { "", "0", "-2", "abc", "4x", "2.5" }) {
        env.set(value);
        INFO("BAYESNET_MAX_THREADS=" << value);
        REQUIRE(CountingSemaphore::threadLimit() == defaultLimit());
    }
}

TEST_CASE("The semaphore of the process uses the thread limit", "[Threads]")
{
    // The singleton is built on first use, possibly by an earlier test case,
    // with the environment of that moment; without BAYESNET_MAX_THREADS in the
    // environment of the test run it is the default limit.
    auto& semaphore = CountingSemaphore::getInstance();
    REQUIRE(semaphore.getMaxCount() >= 1);
    if (std::getenv("BAYESNET_MAX_THREADS") == nullptr) {
        REQUIRE(semaphore.getMaxCount() == defaultLimit());
    }
}
