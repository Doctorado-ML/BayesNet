#ifndef COUNTING_SEMAPHORE_H
#define COUNTING_SEMAPHORE_H
#include <mutex>
#include <condition_variable>
#include <algorithm>
#include <cstdlib>
#include <string>
#include <thread>
#if defined(__linux__)
#include <sched.h>
#endif

class CountingSemaphore {
public:
    static CountingSemaphore& getInstance()
    {
        static CountingSemaphore instance;
        return instance;
    }
    // Delete copy constructor and assignment operator
    CountingSemaphore(const CountingSemaphore&) = delete;
    CountingSemaphore& operator=(const CountingSemaphore&) = delete;
    void acquire()
    {
        std::unique_lock<std::mutex> lock(mtx_);
        cv_.wait(lock, [this]() { return count_ > 0; });
        --count_;
    }
    void release()
    {
        std::lock_guard<std::mutex> lock(mtx_);
        ++count_;
        if (count_ <= max_count_) {
            cv_.notify_one();
        }
    }
    uint getCount() const
    {
        return count_;
    }
    uint getMaxCount() const
    {
        return max_count_;
    }
    // CPUs this process may run on. On Linux it is the affinity mask, which is
    // what Slurm (cgroups), taskset and mpirun --bind-to leave to the process;
    // hardware_concurrency() reports every CPU of the node instead.
    static uint availableCpus()
    {
#if defined(__linux__)
        cpu_set_t set;
        CPU_ZERO(&set);
        if (sched_getaffinity(0, sizeof(set), &set) == 0) {
            int n = CPU_COUNT(&set);
            if (n > 0) {
                return static_cast<uint>(n);
            }
        }
#endif
        return std::max(1u, static_cast<uint>(std::thread::hardware_concurrency()));
    }
    // Number of worker threads that may run at once: BAYESNET_MAX_THREADS when
    // it holds a positive integer, otherwise 95% of the available CPUs.
    static uint threadLimit()
    {
        if (const char* env = std::getenv("BAYESNET_MAX_THREADS")) {
            char* end = nullptr;
            long value = std::strtol(env, &end, 10);
            if (end != env && *end == '\0' && value > 0) {
                return static_cast<uint>(std::min(value, 65536L));
            }
        }
        return std::max(1u, static_cast<uint>(0.95 * availableCpus()));
    }
private:
    CountingSemaphore()
        : max_count_(threadLimit()),
        count_(max_count_)
    {
    }
    std::mutex mtx_;
    std::condition_variable cv_;
    const uint max_count_;
    uint count_;
};
#endif