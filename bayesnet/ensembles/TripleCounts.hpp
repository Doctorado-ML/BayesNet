// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************
// Counts of the A2DE engine.
//
// N(x_i, x_j, x_k, c), the number of training instances with those values of
// three features and that class, is kept once per triple i < j < k. The three
// SP2DE that share the triple, with superparents (i,j), (i,k) and (j,k), read
// the same cell: the feature that is left is the child. Keeping a table per
// pair and child, as Xaode2de did (the engine of 1.5.1, now in tests/), holds
// every count three times.
//
// The counts are integers: with uniform weights a cell depends only on how
// many instances fell in it. They take 16 bits when the training set has up to
// 65,535 instances, which is the largest count there can be, and 32 otherwise.
// Against the doubles of Xaode2de, the memory is 1/12 (1/6 with 32 bits).
//
// The pairs N(x_i, x_j, c), i < j, are kept too: they are the denominators of
// the children and the root of every SP2DE.
//
// The counting is shared out among threads by pairs of features: the task of
// the pair j < k fills its block of pairs and the blocks of the triples
// (i, j, k), i < j, and no other task writes there. The counts are integers,
// so they are the same with any number of threads.
//
// Technique of the engine of the BoostA2DE experiment audit (tests/protocolo.cc).

#ifndef TRIPLECOUNTS_H
#define TRIPLECOUNTS_H
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "bayesnet/utils/CountingSemaphore.h"

namespace bayesnet {
    class TripleCounts {
    public:
        // Largest number of instances whose counts fit in 16 bits
        static constexpr long MAX_INSTANCES_16 = std::numeric_limits<uint16_t>::max();

        // X holds one vector per feature, with the value of every instance.
        // cardinality[f] is the number of values of feature f, and the values
        // go from 0 to cardinality[f] - 1; the classes, from 0 to numClasses - 1.
        // threads is the number of threads that count; 0, as many as the
        // semaphore of the process allows (BAYESNET_MAX_THREADS). They take
        // their turn in that semaphore whatever their number.
        void fit(const std::vector<std::vector<int>>& X, const std::vector<int>& y, const std::vector<int>& cardinality, int numClasses, int threads = 0)
        {
            if (threads < 0) {
                throw std::invalid_argument("TripleCounts: the number of threads cannot be negative");
            }
            if (X.size() != cardinality.size()) {
                throw std::invalid_argument("TripleCounts: " + std::to_string(X.size()) + " features and " + std::to_string(cardinality.size()) + " cardinalities");
            }
            if (numClasses <= 0) {
                throw std::invalid_argument("TripleCounts: the number of classes must be positive");
            }
            for (size_t f = 0; f < X.size(); ++f) {
                if (cardinality[f] <= 0) {
                    throw std::invalid_argument("TripleCounts: the cardinality of feature " + std::to_string(f) + " must be positive");
                }
                if (X[f].size() != y.size()) {
                    throw std::invalid_argument("TripleCounts: feature " + std::to_string(f) + " has " + std::to_string(X[f].size()) + " instances and the class " + std::to_string(y.size()));
                }
            }
            n_ = static_cast<int>(X.size());
            m_ = static_cast<long>(y.size());
            C_ = numClasses;
            s_ = cardinality;
            // Every value in its range, before any of them is used as an index
            for (long t = 0; t < m_; ++t) {
                if (y[t] < 0 || y[t] >= C_) {
                    throw std::out_of_range("TripleCounts: class " + std::to_string(y[t]) + " of instance " + std::to_string(t) + " is out of range");
                }
            }
            for (int f = 0; f < n_; ++f) {
                for (long t = 0; t < m_; ++t) {
                    if (X[f][t] < 0 || X[f][t] >= s_[f]) {
                        throw std::out_of_range("TripleCounts: value " + std::to_string(X[f][t]) + " of feature " + std::to_string(f) + " in instance " + std::to_string(t) + " is out of range");
                    }
                }
            }
            // Offsets of the block of every pair and of every triple
            const size_t numPairs = numPairsOf(n_), numTriples = numTriplesOf(n_);
            pairOffset_.assign(numPairs + 1, 0);
            for (int j = 1; j < n_; ++j) {
                for (int i = 0; i < j; ++i) {
                    pairOffset_[pairIndex(i, j) + 1] = static_cast<size_t>(s_[i]) * s_[j] * C_;
                }
            }
            for (size_t p = 0; p < numPairs; ++p) pairOffset_[p + 1] += pairOffset_[p];
            tripleOffset_.assign(numTriples + 1, 0);
            for (int k = 2; k < n_; ++k) {
                for (int j = 1; j < k; ++j) {
                    for (int i = 0; i < j; ++i) {
                        tripleOffset_[tripleIndex(i, j, k) + 1] = static_cast<size_t>(s_[i]) * s_[j] * s_[k] * C_;
                    }
                }
            }
            for (size_t t = 0; t < numTriples; ++t) tripleOffset_[t + 1] += tripleOffset_[t];
            classCounts_.assign(C_, 0);
            for (long t = 0; t < m_; ++t) classCounts_[y[t]]++;
            // assign and not resize: a second fit must not keep the counts of the first
            wide_ = m_ > MAX_INSTANCES_16;
            pairs16_.clear();
            triples16_.clear();
            pairs32_.clear();
            triples32_.clear();
            if (wide_) {
                pairs32_.assign(pairOffset_.back(), 0);
                triples32_.assign(tripleOffset_.back(), 0);
                count(X, y, pairs32_, triples32_, threads);
            } else {
                pairs16_.assign(pairOffset_.back(), 0);
                triples16_.assign(tripleOffset_.back(), 0);
                count(X, y, pairs16_, triples16_, threads);
            }
        }
        // Instances of class c
        long classCount(int c) const
        {
            return classCounts_.at(c);
        }
        // Instances with x_i = vi, x_j = vj and class c. The two features in any order
        long pair(int i, int j, int vi, int vj, int c) const
        {
            if (i == j) {
                throw std::invalid_argument("TripleCounts: a pair needs two different features");
            }
            if (i > j) {
                std::swap(i, j);
                std::swap(vi, vj);
            }
            const size_t cell = pairOffset_[pairIndex(i, j)] + (static_cast<size_t>(vi) * s_[j] + vj) * C_ + c;
            return wide_ ? pairs32_[cell] : pairs16_[cell];
        }
        // Instances with x_i = vi, x_j = vj, x_k = vk and class c. The three
        // features in any order
        long triple(int i, int j, int k, int vi, int vj, int vk, int c) const
        {
            if (i == j || i == k || j == k) {
                throw std::invalid_argument("TripleCounts: a triple needs three different features");
            }
            if (i > j) {
                std::swap(i, j);
                std::swap(vi, vj);
            }
            if (j > k) {
                std::swap(j, k);
                std::swap(vj, vk);
            }
            if (i > j) {
                std::swap(i, j);
                std::swap(vi, vj);
            }
            const size_t cell = tripleOffset_[tripleIndex(i, j, k)] + ((static_cast<size_t>(vi) * s_[j] + vj) * s_[k] + vk) * C_ + c;
            return wide_ ? triples32_[cell] : triples16_[cell];
        }
        int numFeatures() const { return n_; }
        int numClasses() const { return C_; }
        long numInstances() const { return m_; }
        const std::vector<int>& cardinalities() const { return s_; }
        // Bits of every count: 16 or 32
        int bits() const { return wide_ ? 32 : 16; }
        size_t pairCells() const { return pairOffset_.empty() ? 0 : pairOffset_.back(); }
        size_t tripleCells() const { return tripleOffset_.empty() ? 0 : tripleOffset_.back(); }
        // Memory of the two tables of counts
        size_t bytes() const
        {
            return (pairCells() + tripleCells()) * (wide_ ? sizeof(uint32_t) : sizeof(uint16_t));
        }
        // The same, before reserving anything
        static size_t estimateBytes(const std::vector<int>& cardinality, int numClasses, long numInstances)
        {
            size_t cells = 0;
            const int n = static_cast<int>(cardinality.size());
            for (int j = 1; j < n; ++j) {
                for (int i = 0; i < j; ++i) {
                    const size_t pairCard = static_cast<size_t>(cardinality[i]) * cardinality[j];
                    size_t above = 0; // values of the features after j
                    for (int k = j + 1; k < n; ++k) above += cardinality[k];
                    cells += pairCard * (1 + above) * numClasses;
                }
            }
            return cells * (numInstances > MAX_INSTANCES_16 ? sizeof(uint32_t) : sizeof(uint16_t));
        }
        // Memory of the offsets of the blocks: one per pair and one per triple
        size_t indexBytes() const
        {
            return (pairOffset_.size() + tripleOffset_.size()) * sizeof(size_t);
        }
        static size_t estimateIndexBytes(int numFeatures)
        {
            return (numPairsOf(numFeatures) + 1 + numTriplesOf(numFeatures) + 1) * sizeof(size_t);
        }
        // Cells of the table of pairs: one per pair of values and class
        static size_t estimatePairCells(const std::vector<int>& cardinality, int numClasses)
        {
            size_t cells = 0;
            const int n = static_cast<int>(cardinality.size());
            for (int j = 1; j < n; ++j) {
                for (int i = 0; i < j; ++i) cells += static_cast<size_t>(cardinality[i]) * cardinality[j] * numClasses;
            }
            return cells;
        }
        static size_t numPairsOf(int n) { return n < 2 ? 0 : static_cast<size_t>(n) * (n - 1) / 2; }
        static size_t numTriplesOf(int n) { return n < 3 ? 0 : static_cast<size_t>(n) * (n - 1) * (n - 2) / 6; }
        // The tables themselves, for the engine that reads them cell by cell.
        // The block of the pair i < j starts at pairOffset(i, j), and the cell
        // of (vi, vj, c) is (vi * s_j + vj) * C + c inside it. The block of the
        // triple i < j < k starts at tripleOffset(i, j, k), and its cell of
        // (vi, vj, vk, c) is ((vi * s_j + vj) * s_k + vk) * C + c. Only the
        // tables of the width in use have anything in them.
        bool wide() const { return wide_; }
        size_t pairOffset(int i, int j) const { return pairOffset_[pairIndex(i, j)]; }
        size_t tripleOffset(int i, int j, int k) const { return tripleOffset_[tripleIndex(i, j, k)]; }
        const std::vector<uint16_t>& pairs16() const { return pairs16_; }
        const std::vector<uint32_t>& pairs32() const { return pairs32_; }
        const std::vector<uint16_t>& triples16() const { return triples16_; }
        const std::vector<uint32_t>& triples32() const { return triples32_; }
        // Position of the pair i < j and of the triple i < j < k
        static size_t pairIndex(int i, int j)
        {
            return static_cast<size_t>(j) * (j - 1) / 2 + i;
        }
        static size_t tripleIndex(int i, int j, int k)
        {
            return static_cast<size_t>(k) * (k - 1) * (k - 2) / 6 + static_cast<size_t>(j) * (j - 1) / 2 + i;
        }
    private:
        template <typename T>
        void count(const std::vector<std::vector<int>>& X, const std::vector<int>& y, std::vector<T>& pairs, std::vector<T>& triples, int threads) const
        {
            // The tasks: one per pair j < k
            std::vector<std::pair<int, int>> tasks;
            for (int k = 1; k < n_; ++k) {
                for (int j = 0; j < k; ++j) tasks.emplace_back(j, k);
            }
            auto& semaphore = CountingSemaphore::getInstance();
            const size_t wanted = threads > 0 ? static_cast<size_t>(threads) : semaphore.getMaxCount();
            const size_t workers = std::min(wanted, tasks.size());
            if (workers <= 1) {
                std::vector<size_t> cell(m_);
                for (const auto& task : tasks) countPair(X, y, pairs, triples, task.first, task.second, cell);
                return;
            }
            // The buffers are reserved here: nothing can throw inside a thread
            std::vector<std::vector<size_t>> cells(workers, std::vector<size_t>(m_));
            std::atomic<size_t> next{ 0 };
            auto worker = [&](size_t w) {
                for (size_t task = next.fetch_add(1); task < tasks.size(); task = next.fetch_add(1)) {
                    countPair(X, y, pairs, triples, tasks[task].first, tasks[task].second, cells[w]);
                }
                semaphore.release();
                };
            std::vector<std::thread> pool;
            pool.reserve(workers);
            try {
                for (size_t w = 0; w < workers; ++w) {
                    semaphore.acquire();
                    try {
                        pool.emplace_back(worker, w);
                    }
                    catch (...) {
                        semaphore.release();
                        throw;
                    }
                }
            }
            catch (...) {
                // A thread that could not start: the ones running stop and are waited for
                next.store(tasks.size());
                for (auto& thread : pool) thread.join();
                throw;
            }
            for (auto& thread : pool) thread.join();
        }
        // The pair j < k: its block, and the blocks of the triples (i, j, k), i < j
        template <typename T>
        void countPair(const std::vector<std::vector<int>>& X, const std::vector<int>& y, std::vector<T>& pairs, std::vector<T>& triples, int j, int k,
            std::vector<size_t>& cell) const
        {
            // The cell of every instance in the block of the pair, which is
            // also the cell inside every slice x_i of the triples (i, j, k)
            T* pairBlock = pairs.data() + pairOffset_[pairIndex(j, k)];
            for (long t = 0; t < m_; ++t) {
                cell[t] = (static_cast<size_t>(X[j][t]) * s_[k] + X[k][t]) * C_ + y[t];
                pairBlock[cell[t]]++;
            }
            const size_t stride = static_cast<size_t>(s_[j]) * s_[k] * C_;
            for (int i = 0; i < j; ++i) {
                T* tripleBlock = triples.data() + tripleOffset_[tripleIndex(i, j, k)];
                const int* xi = X[i].data();
                for (long t = 0; t < m_; ++t) {
                    tripleBlock[xi[t] * stride + cell[t]]++;
                }
            }
        }
        int n_ = 0;
        int C_ = 0;
        long m_ = 0;
        bool wide_ = false;
        std::vector<int> s_;                 // cardinality of every feature
        std::vector<long> classCounts_;
        std::vector<size_t> pairOffset_;     // start of the block of every pair, and the end
        std::vector<size_t> tripleOffset_;   // start of the block of every triple, and the end
        std::vector<uint16_t> pairs16_, triples16_;
        std::vector<uint32_t> pairs32_, triples32_;
    };
}
#endif // TRIPLECOUNTS_H
