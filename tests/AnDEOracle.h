// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

#ifndef ANDE_ORACLE_H
#define ANDE_ORACLE_H

// Brute force reference of the AnDE family (Webb et al. 2005, 2012), for the
// tests only. It is the definition written without any optimization: one model
// per set of superparents, each one with its own counts kept in maps, and a
// loop over the models to predict. It shares no code with the engines of the
// library (Xaode, Xaode2de, XSpode, XSp2de), which is the point of it.
//
// Ported from referencia/ande.py of the BoostA2DE experiment audit, with the
// m-estimate and the frequency limit of the AnDE package of Weka added.
//
// Every pseudocount is given in instances and scaled by W / N, the sum of the
// weights over the number of instances, so the result does not depend on the
// weights adding up to 1 or to N. With counts n (sums of weights), K classes,
// |S| the product of the cardinalities of the superparents S and |X_l| the
// cardinality of the child l:
//
//   ADDITIVE (alpha)    a = alpha W / N
//     P(c)             = (n_c + a) / (W + a K)
//     P(x_S | c)       = (n_{c,S} + a) / (n_c + a |S|)
//     P(x_l | c, x_S)  = (n_{c,S,l} + a) / (n_{c,S} + a |X_l|)
//
//   M_ESTIMATE (m)      M = m W / N
//     P(c, x_S)        = (n_{c,S} + M / (K |S|)) / (W + M)        the root is a joint
//     P(x_l | c, x_S)  = (n_{c,S,l} + M / |X_l|) / (n_{c,S} + M)
//
// With weights 1 / N, ADDITIVE with alpha = 1 is the ORIGINAL smoothing of
// BayesNet 1.5.1, and M_ESTIMATE with m = 1 on weights 1 is what Weka computes.

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

namespace ande_oracle {
    enum class Estimate { ADDITIVE, M_ESTIMATE };
    enum class Aggregation {
        JOINT,    // sum of the joints P_S(c, x) and one normalization (Webb)
        POSTERIOR // mean of the normalized posteriors of the models (BayesNet 1.5.1)
    };
    using Instance = std::vector<int>;

    inline std::vector<double> normalizeLog(const std::vector<double>& logs)
    {
        const double top = *std::max_element(logs.begin(), logs.end());
        std::vector<double> result(logs.size());
        long double total = 0.0L;
        for (size_t c = 0; c < logs.size(); ++c) {
            result[c] = std::exp(logs[c] - top);
            total += result[c];
        }
        for (auto& value : result) {
            value = static_cast<double>(value / total);
        }
        return result;
    }
    // First index of the maximum: ties go to the lowest class
    inline int argmax(const std::vector<double>& values)
    {
        int best = 0;
        for (size_t i = 1; i < values.size(); ++i) {
            if (values[i] > values[best]) {
                best = static_cast<int>(i);
            }
        }
        return best;
    }

    // One estimator with the given superparents: none is naive Bayes, one is a
    // SPODE and two a SP2DE.
    class SPnDE {
    public:
        SPnDE(std::vector<int> parents, Estimate estimate, double value) : parents_(std::move(parents)), estimate_(estimate), value_(value) {}
        // X holds one instance per row. Without weights every instance weighs 1 / N.
        void fit(const std::vector<Instance>& X, const std::vector<int>& y, const std::vector<int>& cardinality, int numClasses, const std::vector<double>& weights = {})
        {
            const size_t numInstances = X.size();
            if (numInstances == 0 || y.size() != numInstances || (!weights.empty() && weights.size() != numInstances)) {
                throw std::invalid_argument("ande_oracle: X, y and weights must have the same, positive, number of instances");
            }
            cardinality_ = cardinality;
            numClasses_ = numClasses;
            numFeatures_ = static_cast<int>(cardinality.size());
            classCounts_.clear();
            parentCounts_.clear();
            childCounts_.clear();
            parentFrequency_.clear();
            long double total = 0.0L;
            for (size_t i = 0; i < numInstances; ++i) {
                const double w = weights.empty() ? 1.0 / numInstances : weights[i];
                const auto parentValues = valuesOfParents(X[i]);
                parentFrequency_[parentValues] += 1;
                total += w;
                classCounts_[y[i]] += w;
                parentCounts_[ParentKey{ y[i], parentValues }] += w;
                for (int l = 0; l < numFeatures_; ++l) {
                    if (!isParent(l)) {
                        childCounts_[ChildKey{ y[i], parentValues, l, X[i][l] }] += w;
                    }
                }
            }
            totalWeight_ = static_cast<double>(total);
            scale_ = totalWeight_ / numInstances;
        }
        // log P(c, x) for every class
        std::vector<double> logJoint(const Instance& x) const
        {
            const auto parentValues = valuesOfParents(x);
            double parentsCardinality = 1.0;
            for (int p : parents_) {
                parentsCardinality *= cardinality_[p];
            }
            const double pseudo = value_ * scale_; // alpha W / N, or m W / N
            std::vector<double> result(numClasses_);
            for (int c = 0; c < numClasses_; ++c) {
                const double nc = get(classCounts_, c);
                const double ncs = get(parentCounts_, ParentKey{ c, parentValues });
                double logProb;
                if (estimate_ == Estimate::ADDITIVE) {
                    logProb = std::log((nc + pseudo) / (totalWeight_ + pseudo * numClasses_));
                    if (!parents_.empty()) {
                        logProb += std::log((ncs + pseudo) / (nc + pseudo * parentsCardinality));
                    }
                } else {
                    logProb = std::log((ncs + pseudo / (numClasses_ * parentsCardinality)) / (totalWeight_ + pseudo));
                }
                for (int l = 0; l < numFeatures_; ++l) {
                    if (isParent(l)) {
                        continue;
                    }
                    const double ncsl = get(childCounts_, ChildKey{ c, parentValues, l, x[l] });
                    if (estimate_ == Estimate::ADDITIVE) {
                        logProb += std::log((ncsl + pseudo) / (ncs + pseudo * cardinality_[l]));
                    } else {
                        logProb += std::log((ncsl + pseudo / cardinality_[l]) / (ncs + pseudo));
                    }
                }
                result[c] = logProb;
            }
            return result;
        }
        std::vector<double> posterior(const Instance& x) const
        {
            return normalizeLog(logJoint(x));
        }
        // Training instances (a count, whatever their weights) that have the
        // values that x gives to the superparents
        long parentsFrequency(const Instance& x) const
        {
            auto it = parentFrequency_.find(valuesOfParents(x));
            return it == parentFrequency_.end() ? 0 : it->second;
        }
        const std::vector<int>& parents() const { return parents_; }
    private:
        using ParentKey = std::pair<int, std::vector<int>>; // class, values of the superparents
        struct ChildKey {
            int c;
            std::vector<int> parentValues;
            int feature;
            int value;
            bool operator<(const ChildKey& other) const
            {
                if (c != other.c) return c < other.c;
                if (feature != other.feature) return feature < other.feature;
                if (value != other.value) return value < other.value;
                return parentValues < other.parentValues;
            }
        };
        bool isParent(int feature) const
        {
            return std::find(parents_.begin(), parents_.end(), feature) != parents_.end();
        }
        std::vector<int> valuesOfParents(const Instance& x) const
        {
            std::vector<int> values;
            for (int p : parents_) {
                values.push_back(x[p]);
            }
            return values;
        }
        template <typename Map, typename Key>
        static double get(const Map& counts, const Key& key)
        {
            auto it = counts.find(key);
            return it == counts.end() ? 0.0 : it->second;
        }
        std::vector<int> parents_;
        Estimate estimate_;
        double value_;
        std::vector<int> cardinality_;
        int numClasses_ = 0;
        int numFeatures_ = 0;
        double totalWeight_ = 0.0;
        double scale_ = 0.0;
        std::map<int, double> classCounts_;
        std::map<ParentKey, double> parentCounts_;
        std::map<ChildKey, double> childCounts_;
        std::map<std::vector<int>, long> parentFrequency_;
    };

    // AnDE of the given order: 0 is naive Bayes, 1 is AODE and 2 is A2DE.
    //
    // minFrequency is the frequency limit of Webb and of Weka (F): a model takes
    // part in the prediction of x only if the values that x gives to its
    // superparents appear in at least that many training instances. If no model
    // does, the prediction is that of the order below, as in Weka (A2DE falls
    // back to AODE and AODE to naive Bayes). 0 disables the limit.
    class AnDE {
    public:
        AnDE(int order, Aggregation aggregation, Estimate estimate, double value, long minFrequency)
            : order_(order), aggregation_(aggregation), estimate_(estimate), value_(value), minFrequency_(minFrequency)
        {
            if (order < 0 || order > 2) {
                throw std::invalid_argument("ande_oracle: the order must be 0, 1 or 2");
            }
        }
        void fit(const std::vector<Instance>& X, const std::vector<int>& y, const std::vector<int>& cardinality, int numClasses, const std::vector<double>& weights = {})
        {
            numClasses_ = numClasses;
            models_.clear();
            const int n = static_cast<int>(cardinality.size());
            if (order_ == 0) {
                models_.emplace_back(std::vector<int>{}, estimate_, value_);
            } else if (order_ == 1) {
                for (int i = 0; i < n; ++i) {
                    models_.emplace_back(std::vector<int>{ i }, estimate_, value_);
                }
            } else {
                for (int i = 0; i < n; ++i) {
                    for (int j = i + 1; j < n; ++j) {
                        models_.emplace_back(std::vector<int>{ i, j }, estimate_, value_);
                    }
                }
            }
            for (auto& model : models_) {
                model.fit(X, y, cardinality, numClasses, weights);
            }
            lower_.reset();
            if (order_ > 0) {
                lower_ = std::make_unique<AnDE>(order_ - 1, aggregation_, estimate_, value_, minFrequency_);
                lower_->fit(X, y, cardinality, numClasses, weights);
            }
        }
        // Models that take part in the prediction of x
        std::vector<const SPnDE*> validModels(const Instance& x) const
        {
            std::vector<const SPnDE*> valid;
            for (const auto& model : models_) {
                // Naive Bayes has no superparents for the limit to look at
                if (model.parents().empty() || model.parentsFrequency(x) >= minFrequency_) {
                    valid.push_back(&model);
                }
            }
            return valid;
        }
        std::vector<double> posterior(const Instance& x) const
        {
            const auto valid = validModels(x);
            if (valid.empty()) {
                if (!lower_) {
                    throw std::logic_error("ande_oracle: naive Bayes has no superparents to be left without");
                }
                return lower_->posterior(x);
            }
            std::vector<double> result(numClasses_, 0.0);
            if (aggregation_ == Aggregation::POSTERIOR) {
                std::vector<long double> sum(numClasses_, 0.0L);
                for (const auto* model : valid) {
                    const auto posterior = model->posterior(x);
                    for (int c = 0; c < numClasses_; ++c) {
                        sum[c] += posterior[c];
                    }
                }
                long double total = 0.0L;
                for (auto value : sum) {
                    total += value;
                }
                for (int c = 0; c < numClasses_; ++c) {
                    result[c] = static_cast<double>(sum[c] / total);
                }
                return result;
            }
            // Sum of joints, in logarithms so that many features do not underflow
            std::vector<std::vector<double>> logJoints;
            double top = -INFINITY;
            for (const auto* model : valid) {
                logJoints.push_back(model->logJoint(x));
                top = std::max(top, *std::max_element(logJoints.back().begin(), logJoints.back().end()));
            }
            std::vector<long double> sum(numClasses_, 0.0L);
            long double total = 0.0L;
            for (const auto& logJoint : logJoints) {
                for (int c = 0; c < numClasses_; ++c) {
                    sum[c] += std::exp(logJoint[c] - top);
                }
            }
            for (auto value : sum) {
                total += value;
            }
            for (int c = 0; c < numClasses_; ++c) {
                result[c] = static_cast<double>(sum[c] / total);
            }
            return result;
        }
        int predict(const Instance& x) const
        {
            return argmax(posterior(x));
        }
        // Order of the AnDE that predicts x once the frequency limit is applied
        int orderUsed(const Instance& x) const
        {
            if (!validModels(x).empty() || !lower_) {
                return order_;
            }
            return lower_->orderUsed(x);
        }
        const std::vector<SPnDE>& models() const { return models_; }
    private:
        int order_;
        Aggregation aggregation_;
        Estimate estimate_;
        double value_;
        long minFrequency_;
        int numClasses_ = 0;
        std::vector<SPnDE> models_;
        std::unique_ptr<AnDE> lower_;
    };
}
#endif // ANDE_ORACLE_H
