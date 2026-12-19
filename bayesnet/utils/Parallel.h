// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************
// The loop in threads of the library.
//
// parallelChunks(n, chunk, name, body) calls body(begin, end) for every chunk
// [begin, end) of [0, n), each one in a thread that takes its turn in the
// semaphore of the process (CountingSemaphore), and waits for all of them.
//
// An exception thrown by body reaches the caller: the first one is kept and
// thrown again once every thread has finished, and the chunks that had not
// started are skipped. Thrown inside a std::thread and caught by nobody, it
// would end the process with std::terminate (BayesNet#62). The slot of the
// semaphore is given back whatever happens.

#ifndef BAYESNET_PARALLEL_H
#define BAYESNET_PARALLEL_H
#include <pthread.h>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "CountingSemaphore.h"

namespace bayesnet {
    template <typename Body>
    void parallelChunks(size_t n, size_t chunk, const std::string& name, Body&& body)
    {
        if (n == 0) {
            return;
        }
        chunk = std::max<size_t>(chunk, 1);
        auto& semaphore = CountingSemaphore::getInstance();
        std::exception_ptr error;
        std::mutex errorMutex;
        std::atomic<bool> failed{ false };
        auto worker = [&](size_t begin, size_t end) {
            try {
                const std::string threadName = name + "-" + std::to_string(begin) + "-" + std::to_string(end - begin);
#if defined(__linux__)
                pthread_setname_np(pthread_self(), threadName.c_str());
#else
                pthread_setname_np(threadName.c_str());
#endif
                if (!failed.load()) {
                    body(begin, end);
                }
            }
            catch (...) {
                std::lock_guard<std::mutex> lock(errorMutex);
                if (!error) {
                    error = std::current_exception();
                }
                failed.store(true);
            }
            semaphore.release();
            };
        std::vector<std::thread> threads;
        threads.reserve((n + chunk - 1) / chunk);
        try {
            for (size_t begin = 0; begin < n && !failed.load(); begin += chunk) {
                semaphore.acquire();
                try {
                    threads.emplace_back(worker, begin, std::min(begin + chunk, n));
                }
                catch (...) {
                    // The thread did not start: its slot goes back here
                    semaphore.release();
                    throw;
                }
            }
        }
        catch (...) {
            failed.store(true);
            for (auto& thread : threads) thread.join();
            throw;
        }
        for (auto& thread : threads) thread.join();
        if (error) {
            std::rethrow_exception(error);
        }
    }
}
#endif // BAYESNET_PARALLEL_H
