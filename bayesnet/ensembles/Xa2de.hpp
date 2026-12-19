// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************
// A2DE engine on integer counts.
//
// Every pair of features (p, q) is an SP2DE: the two are superparents of every
// other feature, with the class. The engine keeps no table of probabilities.
// It keeps the counts N(x_i, x_j, x_k, c) once per triple of features
// (TripleCounts) and tables of logarithms indexed by the count, so that to
// predict is to look up and add:
//
//   log P_pq(c, x) = root(c, x_p, x_q) + sum_{k != p,q} log P(x_k | c, x_p, x_q)
//
//   log P(x_k | c, x_p, x_q) = log(N(x_p,x_q,x_k,c) + a_k) - log(N(x_p,x_q,c) + a_k |X_k|)
//
// The first logarithm of a child depends on the cell of the triple, which is
// read once and feeds the three SP2DE that share it. The second one and the
// root depend only on the cell of the pair, and are added up when fitting.
//
// The counts are numbers of instances, so the pseudocounts are the ones the
// smoothing states: with weights of 1 / N, as XA2DE has always fitted, it is
// what Xaode2de, the engine of 1.5.1 (now tests/Xaode2de.hpp), computes with
// sums of weights. The denominator of a child is the count of the pair,
// where Xaode2de adds up the cells of the child: the
// same quantity with another rounding in the last bit.
//
// The answer is the sum of the joints of the pairs, normalized once, as in
// Webb et al. (2012) and in Weka (Aggregation::JOINT, the default):
//
//   P(c | x) = sum_pq P_pq(c, x) / sum_c' sum_pq P_pq(c', x)
//
// or the mean of the posteriors of the pairs, as in BayesNet 1.5.1
// (Aggregation::POSTERIOR). Nothing of the fit depends on it.
//
// With a frequency limit (setMinFrequency), a pair takes part in the
// prediction of an instance only if the values the instance gives to its two
// features appear together in at least that many training instances (Webb et
// al. 2012; -F in Weka). With no pair left the answer is that of AODE with the
// same limit, from the same counts, and with no superparent left either, naive
// Bayes: what the A2DE of Weka does.
//
// Technique of the engine of the BoostA2DE experiment audit (tests/protocolo.cc).

#ifndef XA2DE_ENGINE_H
#define XA2DE_ENGINE_H
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <bayesnet/network/Smoothing.h>
#include <bayesnet/utils/bayesnetUtils.h>
#include <bayesnet/utils/Memory.h>
#include "TripleCounts.hpp"

namespace bayesnet {
    class Xa2de {
    public:
        // How the answers of the pairs become one: the sum of their joints
        // (Webb) or the mean of their posteriors (BayesNet 1.5.1)
        enum class Aggregation { JOINT, POSTERIOR };
        // It can be changed at any moment, fitted or not
        void setAggregation(Aggregation aggregation) { aggregation_ = aggregation; }
        Aggregation aggregation() const { return aggregation_; }
        // Frequency limit: a pair takes part in the prediction of an instance
        // only if its two values appear together in at least this many
        // training instances. 0, the default of the engine, is no limit. It is
        // kept across fits and can be changed after one.
        void setMinFrequency(long minFrequency)
        {
            if (minFrequency < 0) {
                throw std::invalid_argument("Xa2de: the frequency limit must not be negative");
            }
            minFrequency_ = minFrequency;
        }
        long getMinFrequency() const { return minFrequency_; }
        // X holds one vector per feature. Every instance weighs the same.
        // joint_parents is kept for the number of edges it reports: the two
        // superparents are always modelled jointly, as in Xaode2de.
        // threads is the number of threads that count; 0, as many as the
        // semaphore of the process allows.
        // memoryLimit, in bytes, is the most that the fit may take; 0, the
        // physical memory of the machine. What the fit needs is worked out
        // before reserving anything (estimateFitBytes), and over the limit it
        // throws std::runtime_error with both figures. The engine is then left
        // without a model.
        void fit(const std::vector<std::vector<int>>& X, const std::vector<int>& y, const std::vector<std::string>& features, const std::string& className,
            const std::map<std::string, std::vector<int>>& states, const bayesnet::Smoothing& smoothing, const bool joint_parents = true, const int threads = 0,
            const size_t memoryLimit = 0)
        {
            clear();
            jointParents_ = joint_parents;
            smoothing_ = smoothing;
            nFeatures_ = static_cast<int>(X.size());
            features_ = features;
            // Cardinalities from the states map, not from the training maxima: a
            // value only present in test must have its cell (BayesNet#47).
            states_.resize(nFeatures_);
            for (int f = 0; f < nFeatures_; ++f) {
                states_[f] = cardinality(states, features, f, X[f].empty() ? 0 : *std::max_element(X[f].begin(), X[f].end()));
            }
            statesClass_ = cardinality(states, className, y.empty() ? 0 : *std::max_element(y.begin(), y.end()));
            nPairs_ = nFeatures_ * (nFeatures_ - 1) / 2;
            const long instances = static_cast<long>(y.size());
            const size_t needed = estimateFitBytes(states_, statesClass_, instances, threads);
            const size_t limit = memoryLimit > 0 ? memoryLimit : physicalMemory();
            auto description = [&]() {
                return "Xa2de: the model of " + std::to_string(nFeatures_) + " features, " + std::to_string(statesClass_) + " classes and "
                    + std::to_string(instances) + " instances needs " + memoryText(needed) + " to be fitted";
            };
            if (limit > 0 && needed > limit) {
                const std::string what = description() + " and the limit is " + memoryText(limit) + (memoryLimit > 0
                    ? " (the memory limit given: max_memory_gb in XA2DE)" : " (the physical memory of this machine)");
                clear();
                throw std::runtime_error(what);
            }
            try {
                counts_.fit(X, y, states_, statesClass_, threads);
                countSingles(X, y);
                buildTables();
            }
            catch (const std::bad_alloc&) {
                const std::string what = description() + " and the system did not give it";
                clear();
                throw std::runtime_error(what);
            }
            fitted_ = true;
        }
        // Memory that the fitted engine holds for those cardinalities, classes
        // and instances: the counts, the offsets of their blocks, the tables of
        // logarithms and the counts of every feature with the class. It is bytes() once fitted, and nothing is reserved to
        // work it out.
        static size_t estimateBytes(const std::vector<int>& cardinality, int numClasses, long numInstances)
        {
            const size_t values = std::accumulate(cardinality.begin(), cardinality.end(), size_t(0));
            return TripleCounts::estimateBytes(cardinality, numClasses, numInstances) + TripleCounts::estimateIndexBytes(static_cast<int>(cardinality.size()))
                + (TripleCounts::estimatePairCells(cardinality, numClasses) + distinct(cardinality) * static_cast<size_t>(numInstances + 1)) * sizeof(double)
                + values * static_cast<size_t>(numClasses) * sizeof(uint32_t) + cardinality.size() * sizeof(size_t);
        }
        // The most it takes while fitting: besides, the denominators of the
        // children, one table per cardinality, and a buffer of one cell per
        // instance for every thread that counts.
        static size_t estimateFitBytes(const std::vector<int>& cardinality, int numClasses, long numInstances, int threads = 0)
        {
            const size_t wanted = threads > 0 ? static_cast<size_t>(threads) : CountingSemaphore::getInstance().getMaxCount();
            const size_t workers = std::max<size_t>(1, std::min(wanted, TripleCounts::numPairsOf(static_cast<int>(cardinality.size()))));
            return estimateBytes(cardinality, numClasses, numInstances) + distinct(cardinality) * static_cast<size_t>(numInstances + 1) * sizeof(double)
                + workers * static_cast<size_t>(numInstances) * sizeof(size_t);
        }
        // -------------------------------------------------------
        // predict_proba
        // -------------------------------------------------------
        //
        // JOINT: the joints of the pairs are added up and normalized once. They
        // are far below the smallest double with many features, so the largest
        // logarithm is taken out before going back from logarithms.
        //
        // POSTERIOR: the mean of the posteriors of the pairs.
        //
        // A pair for which every class gets 0, which only happens without
        // smoothing, adds nothing. If none does, the answer is the uniform
        // distribution.
        //
        // With a frequency limit, the pairs under it take no part, and with
        // none left the answer is that of AODE (see aode).
        //
        std::vector<double> predict_proba(const std::vector<int>& instance) const
        {
            if (!fitted_) {
                throw std::logic_error("Xa2de has not been fitted");
            }
            checkInstanceRange(instance, states_, nFeatures_, features_, "Xa2de::predict_proba");
            const int C = statesClass_;
            // The pairs that take part: with a frequency limit, those whose
            // two values appear together in that many training instances
            std::vector<char> valid;
            if (minFrequency_ > 0) {
                valid.assign(nPairs_, 0);
                bool any = false;
                for (int q = 1; q < nFeatures_; ++q) {
                    for (int p = 0; p < q; ++p) {
                        if (pairFrequency(p, q, instance[p], instance[q]) >= minFrequency_) {
                            valid[TripleCounts::pairIndex(p, q)] = 1;
                            any = true;
                        }
                    }
                }
                if (!any) {
                    return aode(instance);
                }
            }
            auto takesPart = [&](int pid) { return valid.empty() || valid[pid]; };
            std::vector<double> logs(static_cast<size_t>(nPairs_) * C);
            logJoints(instance, logs);
            std::vector<double> result(C, 0.0);
            if (aggregation_ == Aggregation::JOINT) {
                double maxLog = -std::numeric_limits<double>::infinity();
                for (int pid = 0; pid < nPairs_; ++pid) {
                    if (!takesPart(pid)) continue;
                    const double* l = logs.data() + static_cast<size_t>(pid) * C;
                    maxLog = std::max(maxLog, *std::max_element(l, l + C));
                }
                if (std::isfinite(maxLog)) {
                    for (int pid = 0; pid < nPairs_; ++pid) {
                        if (!takesPart(pid)) continue;
                        const double* l = logs.data() + static_cast<size_t>(pid) * C;
                        for (int c = 0; c < C; ++c) result[c] += std::exp(l[c] - maxLog);
                    }
                }
            } else {
                std::vector<double> post(C);
                for (int pid = 0; pid < nPairs_; ++pid) {
                    if (!takesPart(pid)) continue;
                    const double* l = logs.data() + static_cast<size_t>(pid) * C;
                    const double maxLog = *std::max_element(l, l + C);
                    if (!std::isfinite(maxLog)) continue;
                    double sumExp = 0.0;
                    for (int c = 0; c < C; ++c) {
                        post[c] = std::exp(l[c] - maxLog);
                        sumExp += post[c];
                    }
                    if (sumExp <= 0.0) continue;
                    for (int c = 0; c < C; ++c) result[c] += post[c] / sumExp;
                }
            }
            const double total = std::accumulate(result.begin(), result.end(), 0.0);
            if (total > 0.0) {
                for (auto& p : result) p /= total;
            } else {
                std::fill(result.begin(), result.end(), 1.0 / C);
            }
            return result;
        }
        int predict(const std::vector<int>& instance) const
        {
            auto probs = predict_proba(instance);
            return static_cast<int>(std::distance(probs.begin(), std::max_element(probs.begin(), probs.end())));
        }
        // -------------------------------------------------------
        // Introspection
        // -------------------------------------------------------
        int statesClass() const { return statesClass_; }
        int nFeatures() const { return nFeatures_; }
        int nPairs() const { return nPairs_; }
        int getClassNumStates() const { return statesClass_; }
        const TripleCounts& counts() const { return counts_; }
        // C(n,2) submodels, each with (nFeatures + 1) nodes.
        int getNumberOfNodes() const { return nPairs_ * (nFeatures_ + 1); }
        // Per SP2DE: 3n-4 edges (class->all, both parents->children) plus the
        // sp1-sp2 edge when the superparents are modelled jointly.
        int getNumberOfEdges() const { return nPairs_ * (3 * nFeatures_ - 4 + (jointParents_ ? 1 : 0)); }
        // Cells of the probability tables of the C(n,2) SP2DEs, with the formula
        // of XSp2de::cellsOfSp2de (C + C k1 + C k2 + C k1 k2 + C k1 k2 sum k_l).
        // It is the size of the model, not the memory of the engine, which
        // keeps every count once: see bytes().
        long getNumberOfStates() const
        {
            long cells = 0, all = std::accumulate(states_.begin(), states_.end(), 0L);
            for (int q = 1; q < nFeatures_; ++q) {
                for (int p = 0; p < q; ++p) {
                    const long c = statesClass_, k1 = states_[p], k2 = states_[q];
                    cells += c + c * k1 + c * k2 + c * k1 * k2 + c * k1 * k2 * (all - k1 - k2);
                }
            }
            return cells;
        }
        // Memory of the counts, with the offsets of their blocks, and of the
        // tables of logarithms
        size_t bytes() const
        {
            size_t tables = pairLogs_.size();
            for (const auto& table : numeratorLogs_) tables += table.size();
            return counts_.bytes() + counts_.indexBytes() + tables * sizeof(double) + singles_.size() * sizeof(uint32_t) + singleOffset_.size() * sizeof(size_t);
        }
    private:
        // Number of different cardinalities
        static size_t distinct(std::vector<int> cardinality)
        {
            std::sort(cardinality.begin(), cardinality.end());
            return static_cast<size_t>(std::unique(cardinality.begin(), cardinality.end()) - cardinality.begin());
        }
        // Without a model, and without its memory
        void clear()
        {
            fitted_ = false;
            counts_ = TripleCounts();
            std::vector<std::vector<double>>().swap(numeratorLogs_);
            std::vector<double>().swap(pairLogs_);
            std::vector<uint32_t>().swap(singles_);
            std::vector<size_t>().swap(singleOffset_);
        }
        // N(x_f, c) of every feature, which AODE and naive Bayes need and the
        // counts of the pairs do not give when there is a single feature
        void countSingles(const std::vector<std::vector<int>>& X, const std::vector<int>& y)
        {
            singleOffset_.assign(nFeatures_, 0);
            size_t values = 0;
            for (int f = 0; f < nFeatures_; ++f) {
                singleOffset_[f] = values;
                values += states_[f];
            }
            singles_.assign(values * statesClass_, 0);
            for (int f = 0; f < nFeatures_; ++f) {
                for (size_t i = 0; i < y.size(); ++i) {
                    singles_[(singleOffset_[f] + X[f][i]) * statesClass_ + y[i]]++;
                }
            }
        }
        long single(int f, int value, int c) const { return singles_[(singleOffset_[f] + value) * statesClass_ + c]; }
        // N(x_p, x_q, c), p < q
        long pair(int p, int q, int xp, int xq, int c) const
        {
            const size_t index = counts_.pairOffset(p, q) + (static_cast<size_t>(xp) * states_[q] + xq) * statesClass_ + c;
            return counts_.wide() ? counts_.pairs32()[index] : counts_.pairs16()[index];
        }
        // Training instances with x_p and x_q, p < q
        long pairFrequency(int p, int q, int xp, int xq) const
        {
            long frequency = 0;
            for (int c = 0; c < statesClass_; ++c) frequency += pair(p, q, xp, xq, c);
            return frequency;
        }
        static double logRatio(double numerator, double denominator)
        {
            return denominator <= 0.0 || numerator <= 0.0 ? -std::numeric_limits<double>::infinity() : std::log(numerator / denominator);
        }
        static std::vector<double> normalized(const std::vector<double>& logs)
        {
            std::vector<double> result(logs.size(), 1.0 / logs.size());
            const double top = *std::max_element(logs.begin(), logs.end());
            if (!std::isfinite(top)) return result;
            double sum = 0.0;
            for (size_t c = 0; c < logs.size(); ++c) {
                result[c] = std::exp(logs[c] - top);
                sum += result[c];
            }
            for (auto& value : result) value /= sum;
            return result;
        }
        // -------------------------------------------------------
        // aode: the answer when the frequency limit leaves no pair
        // -------------------------------------------------------
        //
        // The sum of the joints of the SPODE whose superparent value appears
        // in at least minFrequency_ training instances, normalized:
        //
        //   P_p(c, x) = root(c, x_p) prod_{k != p} (N(x_p,x_k,c) + a_k) / (N(x_p,c) + a_k |X_k|)
        //
        // with the root of Xaode: the joint P(c, x_p) with the m-estimate and
        // P(c) P(x_p | c) otherwise. With no superparent left, naive Bayes. It
        // is computed from the counts, without tables: it answers few
        // instances.
        //
        std::vector<double> aode(const std::vector<int>& x) const
        {
            const int C = statesClass_;
            const double N = static_cast<double>(counts_.numInstances());
            auto pseudocount = [&](long card) { return smoothing_.cell(static_cast<int>(card), N, N); };
            std::vector<double> logPrior(C);
            const double aClass = pseudocount(C);
            for (int c = 0; c < C; ++c) {
                logPrior[c] = N <= 0.0 ? -std::log(static_cast<double>(C)) : logRatio(counts_.classCount(c) + aClass, N + aClass * C);
            }
            std::vector<std::vector<double>> joints;
            for (int p = 0; p < nFeatures_; ++p) {
                long frequency = 0;
                for (int c = 0; c < C; ++c) frequency += single(p, x[p], c);
                if (frequency < minFrequency_) continue;
                const long rootCard = jointRoot_ ? static_cast<long>(C) * states_[p] : states_[p];
                const double aRoot = pseudocount(rootCard);
                std::vector<double> joint(C);
                for (int c = 0; c < C; ++c) {
                    const double parent = static_cast<double>(single(p, x[p], c));
                    joint[c] = jointRoot_ ? logRatio(parent + aRoot, N + aRoot * rootCard)
                        : logPrior[c] + logRatio(parent + aRoot, counts_.classCount(c) + aRoot * rootCard);
                    for (int k = 0; k < nFeatures_; ++k) {
                        if (k == p) continue;
                        const double a = pseudocount(states_[k]);
                        const long together = p < k ? pair(p, k, x[p], x[k], c) : pair(k, p, x[k], x[p], c);
                        joint[c] += logRatio(together + a, parent + a * states_[k]);
                    }
                }
                joints.push_back(joint);
            }
            if (joints.empty()) {
                return naiveBayes(x, logPrior);
            }
            double top = -std::numeric_limits<double>::infinity();
            for (const auto& joint : joints) top = std::max(top, *std::max_element(joint.begin(), joint.end()));
            std::vector<double> result(C, 1.0 / C);
            if (!std::isfinite(top)) return result;
            std::fill(result.begin(), result.end(), 0.0);
            for (const auto& joint : joints) {
                for (int c = 0; c < C; ++c) result[c] += std::exp(joint[c] - top);
            }
            const double total = std::accumulate(result.begin(), result.end(), 0.0);
            for (auto& value : result) value /= total;
            return result;
        }
        // P(c) prod_k P(x_k | c), a table per feature with either smoothing
        std::vector<double> naiveBayes(const std::vector<int>& x, const std::vector<double>& logPrior) const
        {
            const double N = static_cast<double>(counts_.numInstances());
            std::vector<double> logs(logPrior);
            for (int k = 0; k < nFeatures_; ++k) {
                const double a = smoothing_.cell(states_[k], N, N);
                for (int c = 0; c < statesClass_; ++c) {
                    logs[c] += logRatio(single(k, x[k], c) + a, counts_.classCount(c) + a * states_[k]);
                }
            }
            return normalized(logs);
        }
        // Tables of logarithms, built once the counts are in.
        void buildTables()
        {
            const int C = statesClass_;
            const long m = counts_.numInstances();
            const double N = static_cast<double>(m);
            // The counts are instances: the sum of the weights is N
            auto pseudocount = [&](long card) { return smoothing_.cell(static_cast<int>(card), N, N); };
            auto logOrMinusInfinity = [](double numerator, double denominator) {
                return denominator <= 0.0 ? -std::numeric_limits<double>::infinity() : std::log(numerator / denominator);
            };
            jointRoot_ = smoothing_.jointRoot();
            // The different cardinalities of the features, and how many have each
            cards_.clear();
            cardIndex_.assign(nFeatures_, 0);
            for (int f = 0; f < nFeatures_; ++f) {
                auto it = std::find(cards_.begin(), cards_.end(), states_[f]);
                if (it == cards_.end()) {
                    cards_.push_back(states_[f]);
                    it = cards_.end() - 1;
                }
                cardIndex_[f] = static_cast<int>(it - cards_.begin());
            }
            std::vector<int> cardCount(cards_.size(), 0);
            for (int f = 0; f < nFeatures_; ++f) cardCount[cardIndex_[f]]++;
            // numeratorLogs_[u][t] = log(t + a), the numerator of a child whose
            // cardinality is cards_[u], for a cell with t instances.
            // denominators[u][t] = log(t + a |X|), its denominator for a pair
            // with t instances. Without smoothing an empty pair has empty
            // children, 0 / 0: the numerator already gives its probability of
            // 0, and the denominator adds nothing.
            numeratorLogs_.assign(cards_.size(), std::vector<double>(m + 1));
            std::vector<std::vector<double>> denominators(cards_.size(), std::vector<double>(m + 1));
            for (size_t u = 0; u < cards_.size(); ++u) {
                const double a = pseudocount(cards_[u]);
                for (long t = 0; t <= m; ++t) {
                    numeratorLogs_[u][t] = std::log(t + a);
                    const double denominator = t + a * cards_[u];
                    denominators[u][t] = denominator <= 0.0 ? 0.0 : std::log(denominator);
                }
            }
            // p(c)
            std::vector<double> logPrior(C, 0.0);
            if (!jointRoot_) {
                const double a = pseudocount(C);
                for (int c = 0; c < C; ++c) {
                    logPrior[c] = m <= 0 ? -std::log(static_cast<double>(C)) : logOrMinusInfinity(counts_.classCount(c) + a, N + a * C);
                }
            }
            // pairLogs_: for every cell of every pair, what the SP2DE of that
            // pair adds whatever the children are: the root and the
            // denominators of its n - 2 children.
            pairLogs_.assign(counts_.pairCells(), 0.0);
            for (int q = 1; q < nFeatures_; ++q) {
                for (int p = 0; p < q; ++p) {
                    const long pairCard = static_cast<long>(states_[p]) * states_[q];
                    // With the m-estimate the root is the joint p(c, x_p, x_q),
                    // a single table of C * pairCard cells over every instance,
                    // as in Webb and in Weka. Otherwise it is p(c) p(x_p, x_q | c)
                    const long rootCard = jointRoot_ ? C * pairCard : pairCard;
                    const double a = pseudocount(rootCard);
                    std::vector<int> children(cardCount);
                    children[cardIndex_[p]]--;
                    children[cardIndex_[q]]--;
                    const size_t offset = counts_.pairOffset(p, q);
                    for (long cell = 0; cell < pairCard; ++cell) {
                        for (int c = 0; c < C; ++c) {
                            const size_t index = offset + cell * C + c;
                            const long t = counts_.wide() ? counts_.pairs32()[index] : counts_.pairs16()[index];
                            double value = logPrior[c] + logOrMinusInfinity(t + a, (jointRoot_ ? N : counts_.classCount(c)) + a * rootCard);
                            for (size_t u = 0; u < cards_.size(); ++u) {
                                if (children[u]) value -= children[u] * denominators[u][t];
                            }
                            pairLogs_[index] = value;
                        }
                    }
                }
            }
        }
        // log P_pq(c, x) of every pair, in the order of TripleCounts::pairIndex
        void logJoints(const std::vector<int>& x, std::vector<double>& logs) const
        {
            const int C = statesClass_;
            for (int q = 1; q < nFeatures_; ++q) {
                for (int p = 0; p < q; ++p) {
                    const double* from = pairLogs_.data() + counts_.pairOffset(p, q) + (static_cast<size_t>(x[p]) * states_[q] + x[q]) * C;
                    std::copy(from, from + C, logs.data() + TripleCounts::pairIndex(p, q) * C);
                }
            }
            if (counts_.wide()) {
                addChildren(x, counts_.triples32().data(), logs);
            } else {
                addChildren(x, counts_.triples16().data(), logs);
            }
        }
        // Every triple i < j < k is read once: its cell is the child k of the
        // pair (i, j), the child j of (i, k) and the child i of (j, k)
        template <typename T>
        void addChildren(const std::vector<int>& x, const T* triples, std::vector<double>& logs) const
        {
            const int C = statesClass_;
            for (int k = 2; k < nFeatures_; ++k) {
                const double* logK = numeratorLogs_[cardIndex_[k]].data();
                for (int j = 1; j < k; ++j) {
                    const double* logJ = numeratorLogs_[cardIndex_[j]].data();
                    const size_t inSlice = (static_cast<size_t>(x[j]) * states_[k] + x[k]) * C;
                    const size_t stride = static_cast<size_t>(states_[j]) * states_[k] * C;
                    double* pairJK = logs.data() + TripleCounts::pairIndex(j, k) * C;
                    for (int i = 0; i < j; ++i) {
                        const double* logI = numeratorLogs_[cardIndex_[i]].data();
                        const T* cell = triples + counts_.tripleOffset(i, j, k) + x[i] * stride + inSlice;
                        double* pairIJ = logs.data() + TripleCounts::pairIndex(i, j) * C;
                        double* pairIK = logs.data() + TripleCounts::pairIndex(i, k) * C;
                        for (int c = 0; c < C; ++c) {
                            const size_t t = cell[c];
                            pairIJ[c] += logK[t];
                            pairIK[c] += logJ[t];
                            pairJK[c] += logI[t];
                        }
                    }
                }
            }
        }
        std::vector<int> states_;            // cardinality per feature
        std::vector<std::string> features_;  // feature names, for error messages
        int nFeatures_ = 0;
        int statesClass_ = 0;
        int nPairs_ = 0;
        bool fitted_ = false;
        TripleCounts counts_;
        std::vector<int> cards_;             // the different cardinalities of the features
        std::vector<int> cardIndex_;         // which of them every feature has
        std::vector<std::vector<double>> numeratorLogs_; // [cardinality][count]
        std::vector<double> pairLogs_;       // per cell of every pair: root and denominators
        bayesnet::Smoothing smoothing_;
        // The root tables are joints p(c, x_p, x_q) (m-estimate)
        bool jointRoot_ = false;
        bool jointParents_ = true;
        Aggregation aggregation_ = Aggregation::JOINT;
        long minFrequency_ = 0;
        std::vector<uint32_t> singles_;      // N(x_f, c): [singleOffset_[f] + value] * classes + c
        std::vector<size_t> singleOffset_;
    };
}
#endif // XA2DE_ENGINE_H
