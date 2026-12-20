// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2025 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************
// Based on the Geoff. I. Webb A1DE java algorithm
// https://weka.sourceforge.io/packageMetaData/AnDE/Latest.html

#ifndef XAODE_H
#define XAODE_H
#include <vector>
#include <map>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <string>
#include <cmath>
#include <limits>
#include <sstream>
#include <torch/torch.h>
#include <bayesnet/network/Smoothing.h>
#include <bayesnet/utils/bayesnetUtils.h>
#include <bayesnet/utils/Memory.h>


namespace bayesnet {
    class Xaode {
    public:
        // -------------------------------------------------------
        // The Xaode can be EMPTY (just created), in COUNTS mode (accumulating raw counts)
        // or PROBS mode (storing conditional probabilities).
        enum class MatrixState {
            EMPTY,
            COUNTS,
            PROBS
        };
        std::vector<double> significance_models_;
        Xaode() : nFeatures_{ 0 }, statesClass_{ 0 }, matrixState_{ MatrixState::EMPTY } {}
        // -------------------------------------------------------
        // fit
        // -------------------------------------------------------
        //
        // Classifiers interface
        // all parameter decide if the model is initialized with all the parents active or none of them
        //
        // states.size() = nFeatures + 1,
        //   where states.back() = number of class states.
        //
        // We'll store:
        //  1) log p(c) + log p(x_i=si | c) in classFeatureProbs_
        //  2) log p(x_j=sj | c, x_i=si) in data_ and dataOpp_, one for each
        //     of the two features of a pair that can be the superparent.
        //
        // Internally, in COUNTS mode, data_ accumulates raw counts, once per
        // pair, then computeProbabilities(...) turns them into the logarithms
        // of the conditionals. The predictions add logarithms.
        // Cells of each of the two tables of pairs for features with those
        // numbers of states: sum over the pairs i < j of k_i k_j, times the
        // classes. In 64 bits: it does not fit in an int with a few thousand
        // states in all (BayesNet#60)
        static size_t tableCells(const std::vector<int>& states, int statesClass)
        {
            size_t cells = 0, before = 0;
            for (int k : states) {
                cells += before * static_cast<size_t>(k);
                before += static_cast<size_t>(k);
            }
            return cells * static_cast<size_t>(statesClass);
        }
        void fit(std::vector<std::vector<int>>& X, std::vector<int>& y, const std::vector<std::string>& features, const std::string& className, std::map<std::string, std::vector<int>>& states, const torch::Tensor& weights, const bool all_parents, const bayesnet::Smoothing& smoothing)
        {
            int num_instances = X[0].size();
            nFeatures_ = X.size();

            significance_models_.assign(nFeatures_, (all_parents ? 1.0 : 0.0));
            active_parents.clear();
            // Cardinalities from the states map, not from the training maxima: a
            // value only present in test must have its cell (BayesNet#47).
            features_ = features;
            states_.clear();
            for (int i = 0; i < nFeatures_; i++) {
                if (all_parents) active_parents.push_back(i);
                states_.push_back(cardinality(states, features, i, *max_element(X[i].begin(), X[i].end())));
            }
            states_.push_back(cardinality(states, className, *max_element(y.begin(), y.end())));
            //
            statesClass_ = states_.back();
            // assign and not resize: an engine that is fitted again must not keep
            // the counts of its previous fit
            classCounts_.assign(statesClass_, 0.0);
            classPriors_.assign(statesClass_, 0.0);
            //
            // Initialize data structures
            //
            active_parents.resize(nFeatures_);
            int totalStates = std::accumulate(states_.begin(), states_.end(), 0) - statesClass_;

            // For p(x_i=si | c), we store them in a 1D array classFeatureProbs_ after we compute.
            // We'll need the offsets for each feature i in featureClassOffset_.
            featureClassOffset_.resize(nFeatures_);
            // We'll store p(x_child=sj | c, x_sp=si) for each pair (i<j).
            // So data_(i, si, j, sj, c) indexes into a big 1D array with an offset.
            // For p(x_i=si | c), we store them in a 1D array classFeatureProbs_ after we compute.
            // We'll need the offsets for each feature i in featureClassOffset_.
            featureClassOffset_.resize(nFeatures_);
            pairOffset_.resize(totalStates);
            int feature_offset = 0;
            // Sizes and positions of the tables of pairs in 64 bits: they grow
            // with the square of the sum of the states and exceed the range of
            // an int with a few thousand of them (BayesNet#60)
            size_t runningOffset = 0;
            int feature = 0;
            size_t index = 0;
            for (int i = 0; i < nFeatures_; ++i) {
                featureClassOffset_[i] = feature_offset;
                feature_offset += states_[i];
                for (int j = 0; j < states_[i]; ++j) {
                    pairOffset_[feature++] = index;
                    index += runningOffset;
                }
                runningOffset += states_[i];
            }
            const size_t totalSize = index * static_cast<size_t>(statesClass_);
            // The two tables of pairs are the memory of the model: if they do
            // not fit, say so before reserving them
            const size_t needed = 2 * totalSize * sizeof(double);
            const size_t available = physicalMemory();
            if (available > 0 && needed > available) {
                throw std::runtime_error("Xaode: the model of " + std::to_string(nFeatures_) + " features, " + std::to_string(totalStates)
                    + " values in all and " + std::to_string(statesClass_) + " classes needs " + memoryText(needed)
                    + " and the physical memory of this machine is " + memoryText(available));
            }
            data_.assign(totalSize, 0.0);
            dataOpp_.assign(totalSize, 0.0);

            classFeatureCounts_.assign(feature_offset * statesClass_, 0.0);
            classFeatureProbs_.assign(feature_offset * statesClass_, 0.0);
            naiveBayesLogs_.assign(feature_offset * statesClass_, 0.0);
            valueFrequency_.assign(feature_offset, 0);

            matrixState_ = MatrixState::COUNTS;
            //
            // Add samples
            //
            std::vector<int> instance(nFeatures_ + 1);
            for (int n_instance = 0; n_instance < num_instances; n_instance++) {
                for (int feature = 0; feature < nFeatures_; feature++) {
                    instance[feature] = X[feature][n_instance];
                    // Instances with every value, whatever their weight: what
                    // the frequency limit looks at
                    valueFrequency_[featureClassOffset_[feature] + instance[feature]] += 1;
                }
                instance[nFeatures_] = y[n_instance];
                addSample(instance, weights[n_instance].item<double>());
            }
            smoothing_ = smoothing;
            numInstances_ = num_instances;
            computeProbabilities();
        }
        std::string to_string() const
        {
            std::ostringstream ostream;
            ostream << "-------- Xaode.status --------" << std::endl
                << "- nFeatures = " << nFeatures_ << std::endl
                << "- statesClass = " << statesClass_ << std::endl
                << "- matrixState = " << (matrixState_ == MatrixState::COUNTS ? "COUNTS" : "PROBS") << std::endl;
            ostream << "- states: size: " << states_.size() << std::endl;
            for (int s : states_) ostream << s << " "; ostream << std::endl;
            ostream << "- classCounts: size: " << classCounts_.size() << std::endl;
            for (double cc : classCounts_) ostream << cc << " "; ostream << std::endl;
            ostream << "- classPriors: size: " << classPriors_.size() << std::endl;
            for (double cp : classPriors_) ostream << cp << " "; ostream << std::endl;
            ostream << "- classFeatureCounts: size: " << classFeatureCounts_.size() << std::endl;
            for (double cfc : classFeatureCounts_) ostream << cfc << " "; ostream << std::endl;
            ostream << "- classFeatureProbs: size: " << classFeatureProbs_.size() << std::endl;
            for (double cfp : classFeatureProbs_) ostream << cfp << " "; ostream << std::endl;
            ostream << "- featureClassOffset: size: " << featureClassOffset_.size() << std::endl;
            for (int f : featureClassOffset_) ostream << f << " "; ostream << std::endl;
            ostream << "- pairOffset_: size: " << pairOffset_.size() << std::endl;
            for (size_t p : pairOffset_) ostream << p << " "; ostream << std::endl;
            ostream << "- data: size: " << data_.size() << std::endl;
            for (double d : data_) ostream << d << " "; ostream << std::endl;
            ostream << "- dataOpp: size: " << dataOpp_.size() << std::endl;
            for (double d : dataOpp_) ostream << d << " "; ostream << std::endl;
            ostream << "--------------------------------" << std::endl;
            std::string output = ostream.str();
            return output;
        }
        // -------------------------------------------------------
        // addSample (only in COUNTS mode)
        // -------------------------------------------------------
        // 
        // instance should have the class at the end.
        // 
        void addSample(const std::vector<int>& instance, double weight)
        {
            //
            // (A) increment classCounts_
            // (B) increment feature–class counts => for p(x_i|c)
            // (C) increment pair (superparent= i, child= j) counts => data_ 
            //
            int c = instance.back();
            if (weight <= 0.0) {
                return;
            }
            // (A) increment classCounts_
            classCounts_[c] += weight;

            // (B,C)
            // We'll store raw counts now and turn them into p(child| c, superparent) later.
            int fcIndex, sp, sc;
            size_t idx, i_offset;
            for (int parent = 0; parent < nFeatures_; ++parent) {
                sp = instance[parent];
                // (B) increment feature–class counts => for p(x_i|c)
                fcIndex = (featureClassOffset_[parent] + sp) * statesClass_ + c;
                classFeatureCounts_[fcIndex] += weight;
                // (C) increment pair (superparent= i, child= j) counts => data_
                i_offset = pairOffset_[featureClassOffset_[parent] + sp];
                for (int child = 0; child < parent; ++child) {
                    sc = instance[child];
                    idx = (i_offset + featureClassOffset_[child] + sc) * statesClass_ + c;
                    data_[idx] += weight;
                }
            }
        }
        // -------------------------------------------------------
        // computeProbabilities
        // -------------------------------------------------------
        //
        // Once all samples are added in COUNTS mode, call this to:
        //  1) compute p(c) => classPriors_
        //  2) compute p(x_i=si | c) => classFeatureProbs_
        //  3) compute p(x_j=sj | c, x_i=si) => data_ (for i<j) dataOpp_ (for i>j)
        //
        // Per-cell pseudocount of a table whose distributed variable has
        // `cardinality` states, in units of weight
        double smoothingPseudocount(int cardinality) const
        {
            return smoothing_.cell(cardinality, weightSum_, static_cast<double>(numInstances_));
        }
        // Logarithm of a smoothed probability. A table with nothing in it and
        // no smoothing (0 / 0) is a probability of 0, as an empty cell is
        static double logProbability(double numerator, double denominator)
        {
            return denominator <= 0.0 ? -std::numeric_limits<double>::infinity() : std::log(numerator / denominator);
        }
        void computeProbabilities()
        {
            if (matrixState_ != MatrixState::COUNTS) {
                throw std::logic_error("computeProbabilities: must be in COUNTS mode.");
            }
            double totalCount = std::accumulate(classCounts_.begin(), classCounts_.end(), 0.0);
            weightSum_ = totalCount;
            // (1) p(c)
            if (totalCount <= 0.0) {
                // fallback => uniform
                double unif = 1.0 / statesClass_;
                for (int c = 0; c < statesClass_; ++c) {
                    classPriors_[c] = unif;
                }
            } else {
                const double a = smoothingPseudocount(statesClass_);
                for (int c = 0; c < statesClass_; ++c) {
                    classPriors_[c] = (classCounts_[c] + a) / (totalCount + a * statesClass_);
                }
            }
            // (2) The root of every SPODE, in logarithms => classFeatureProbs_.
            // log p(c) + log p(x_i=si | c), or, with the m-estimate, the
            // logarithm of the joint p(c, x_i=si): a single table of
            // statesClass_ * sf cells over the whole weight, as in Webb and in
            // Weka
            int idx, sf;
            double denom;
            jointRoot_ = smoothing_.jointRoot();
            for (int feature = 0; feature < nFeatures_; ++feature) {
                sf = states_[feature];
                const int rootCard = jointRoot_ ? statesClass_ * sf : sf;
                const double a = smoothingPseudocount(rootCard);
                for (int c = 0; c < statesClass_; ++c) {
                    denom = (jointRoot_ ? totalCount : classCounts_[c]) + a * rootCard;
                    const double logPrior = jointRoot_ ? 0.0 : std::log(classPriors_[c]);
                    for (int sf_value = 0; sf_value < sf; ++sf_value) {
                        idx = (featureClassOffset_[feature] + sf_value) * statesClass_ + c;
                        classFeatureProbs_[idx] = logPrior + logProbability(classFeatureCounts_[idx] + a, denom);
                    }
                }
                // Naive Bayes, the answer when the frequency limit leaves no
                // superparent: log p(x_i=si | c), a table per feature with
                // either smoothing
                const double aFeature = smoothingPseudocount(sf);
                for (int c = 0; c < statesClass_; ++c) {
                    for (int sf_value = 0; sf_value < sf; ++sf_value) {
                        idx = (featureClassOffset_[feature] + sf_value) * statesClass_ + c;
                        naiveBayesLogs_[idx] = logProbability(classFeatureCounts_[idx] + aFeature, classCounts_[c] + aFeature * sf);
                    }
                }
            }
            // (3) The children, in logarithms. The counts are kept once per
            // pair of features and give the two tables:
            // log p(x_c=sc | c, x_p=sp) => data_(parent,sp,child,sc,c)
            // log p(x_p=sp | c, x_c=sc) => dataOpp_(child,sc,parent,sp,c)
            //                    C(x_c, x_p, c) + a
            // P(x_p | x_c, c) = -----------------------------------
            //                           C(x_c, c) + a |X_p|
            double pcc_count, pc_count, cc_count;
            int part2, p1, part2_class, p1_class;
            size_t part1, pairIdx;
            for (int parent = 1; parent < nFeatures_; ++parent) {
                const double aParent = smoothingPseudocount(states_[parent]);
                for (int sp = 0; sp < states_[parent]; ++sp) {
                    p1 = featureClassOffset_[parent] + sp;
                    part1 = pairOffset_[p1];
                    p1_class = p1 * statesClass_;
                    for (int child = 0; child < parent; ++child) {
                        const double aChild = smoothingPseudocount(states_[child]);
                        for (int sc = 0; sc < states_[child]; ++sc) {
                            part2 = featureClassOffset_[child] + sc;
                            part2_class = part2 * statesClass_;
                            for (int c = 0; c < statesClass_; c++) {
                                pairIdx = (part1 + part2) * statesClass_ + c;
                                // Parent, Child, Class Count
                                pcc_count = data_[pairIdx];
                                // Parent, Class count
                                pc_count = classFeatureCounts_[p1_class + c];
                                // Child, Class count
                                cc_count = classFeatureCounts_[part2_class + c];
                                // log p(x_c=sc | c, x_p=sp)
                                data_[pairIdx] = logProbability(pcc_count + aChild, pc_count + aChild * states_[child]);
                                // log p(x_p=sp | c, x_c=sc)
                                dataOpp_[pairIdx] = logProbability(pcc_count + aParent, cc_count + aParent * states_[parent]);
                            }
                        }
                    }
                }
            }
            matrixState_ = MatrixState::PROBS;
        }
        // -------------------------------------------------------
        // logJoints
        // -------------------------------------------------------
        //
        // log P_sp(c, x) of every active SPODE and every class:
        //   log P(c, x_sp) + sum_{i != sp} log p(x_i | c, x_sp)
        // A sum of logarithms, so that many features do not underflow. The rows
        // of the superparents that are not active are left untouched.
        //
        void logJoints(const std::vector<int>& instance, const std::vector<char>& active, std::vector<double>& joints) const
        {
            for (int feature = 0; feature < nFeatures_; ++feature) {
                if (!active[feature]) continue;
                const int localOffset = (featureClassOffset_[feature] + instance[feature]) * statesClass_;
                for (int c = 0; c < statesClass_; ++c) {
                    joints[feature * statesClass_ + c] = classFeatureProbs_[localOffset + c];
                }
            }
            // Every pair of features is read once and feeds its two SPODEs:
            // data_ has log p(x_child | c, x_parent) and dataOpp_ has
            // log p(x_parent | c, x_child), with child < parent
            for (int parent = 1; parent < nFeatures_; ++parent) {
                const size_t parent_offset = pairOffset_[featureClassOffset_[parent] + instance[parent]];
                for (int child = 0; child < parent; ++child) {
                    if (!active[parent] && !active[child]) continue;
                    const size_t base = (parent_offset + featureClassOffset_[child] + instance[child]) * statesClass_;
                    for (int c = 0; c < statesClass_; ++c) {
                        if (active[parent]) joints[parent * statesClass_ + c] += data_[base + c];
                        if (active[child]) joints[child * statesClass_ + c] += dataOpp_[base + c];
                    }
                }
            }
        }
        std::vector<char> activeMask() const
        {
            std::vector<char> active(nFeatures_, 0);
            for (int parent : active_parents) {
                if (parent >= 0 && parent < nFeatures_) active[parent] = 1;
            }
            return active;
        }
        // -------------------------------------------------------
        // predict_proba_spode
        // -------------------------------------------------------
        //
        // Single-superparent approach:
        // P(c | x) ∝ p(c) * p(x_sp| c) * ∏_{i≠sp} p(x_i | c, x_sp)
        //
        // 'instance' should have size == nFeatures_ (no class).
        // sp in [0..nFeatures_). A superparent that is not active answers zeros.
        //
        std::vector<double> predict_proba_spode(const std::vector<int>& instance, int parent) const
        {
            auto spodeProbs = std::vector<double>(statesClass_, 0.0);
            if (std::find(active_parents.begin(), active_parents.end(), parent) == active_parents.end()) {
                return spodeProbs;
            }
            checkInstanceRange(instance, states_, nFeatures_, features_, "Xaode::predict_proba_spode");
            std::vector<char> active(nFeatures_, 0);
            active[parent] = 1;
            std::vector<double> joints(static_cast<size_t>(nFeatures_) * statesClass_, 0.0);
            logJoints(instance, active, joints);
            const double* row = joints.data() + static_cast<size_t>(parent) * statesClass_;
            const double top = *std::max_element(row, row + statesClass_);
            if (!std::isfinite(top)) {
                // Every class has a probability of 0 (only without smoothing)
                std::fill(spodeProbs.begin(), spodeProbs.end(), 1.0 / statesClass_);
                return spodeProbs;
            }
            for (int c = 0; c < statesClass_; ++c) {
                spodeProbs[c] = std::exp(row[c] - top);
            }
            normalize(spodeProbs);
            return spodeProbs;
        }
        int predict_spode(const std::vector<int>& instance, int parent) const
        {
            auto probs = predict_proba_spode(instance, parent);
            return (int)std::distance(probs.begin(), std::max_element(probs.begin(), probs.end()));
        }
        // -------------------------------------------------------
        // predict_proba
        // -------------------------------------------------------
        //
        // P(c | x) ∝ sum_sp significance_sp * P_sp(c, x)
        //
        // The sum of the joints of the active SPODEs, normalized once. The
        // joints are computed in logarithms and brought back with the largest
        // of them as the reference (log-sum-exp).
        //
        // 'instance' should have size == nFeatures_ (no class). If every class
        // gets 0 from every SPODE, which only happens without smoothing, the
        // answer is the uniform distribution. Whoever takes the class of the
        // largest probability must take the first one on a tie.
        //
        std::vector<double> predict_proba(const std::vector<int>& instance) const
        {
            auto probs = std::vector<double>(statesClass_, 0.0);
            checkInstanceRange(instance, states_, nFeatures_, features_, "Xaode::predict_proba");
            // The SPODEs that take part: active, with some significance and,
            // with a frequency limit, with a superparent value that appears in
            // at least that many training instances
            auto valid = activeMask();
            bool any = false;
            for (int feature = 0; feature < nFeatures_; ++feature) {
                if (valid[feature] && (significance_models_[feature] <= 0.0
                    || valueFrequency_[featureClassOffset_[feature] + instance[feature]] < minFrequency_)) {
                    valid[feature] = 0;
                }
                any = any || valid[feature];
            }
            if (!any && minFrequency_ > 0) {
                return naiveBayes(instance);
            }
            std::vector<double> joints(static_cast<size_t>(nFeatures_) * statesClass_, 0.0);
            logJoints(instance, valid, joints);
            double top = -std::numeric_limits<double>::infinity();
            for (int feature = 0; feature < nFeatures_; ++feature) {
                if (!valid[feature]) continue;
                for (int c = 0; c < statesClass_; ++c) {
                    top = std::max(top, joints[feature * statesClass_ + c]);
                }
            }
            double sum = 0.0;
            if (std::isfinite(top)) {
                for (int feature = 0; feature < nFeatures_; ++feature) {
                    if (!valid[feature]) continue;
                    for (int c = 0; c < statesClass_; ++c) {
                        probs[c] += std::exp(joints[feature * statesClass_ + c] - top) * significance_models_[feature];
                    }
                }
                sum = std::accumulate(probs.begin(), probs.end(), 0.0);
            }
            if (!(sum > 0.0) || !std::isfinite(sum)) {
                std::fill(probs.begin(), probs.end(), 1.0 / statesClass_);
                return probs;
            }
            for (auto& p : probs) p /= sum;
            return probs;
        }
        // -------------------------------------------------------
        // naiveBayes
        // -------------------------------------------------------
        //
        // P(c | x) ∝ p(c) * ∏_i p(x_i | c), in logarithms. What the A1DE of
        // Weka answers when the frequency limit leaves no superparent.
        //
        std::vector<double> naiveBayes(const std::vector<int>& instance) const
        {
            std::vector<double> logs(statesClass_);
            for (int c = 0; c < statesClass_; ++c) {
                logs[c] = std::log(classPriors_[c]);
            }
            for (int feature = 0; feature < nFeatures_; ++feature) {
                const int localOffset = (featureClassOffset_[feature] + instance[feature]) * statesClass_;
                for (int c = 0; c < statesClass_; ++c) {
                    logs[c] += naiveBayesLogs_[localOffset + c];
                }
            }
            std::vector<double> probs(statesClass_, 1.0 / statesClass_);
            const double top = *std::max_element(logs.begin(), logs.end());
            if (!std::isfinite(top)) {
                return probs;
            }
            double sum = 0.0;
            for (int c = 0; c < statesClass_; ++c) {
                probs[c] = std::exp(logs[c] - top);
                sum += probs[c];
            }
            for (auto& p : probs) p /= sum;
            return probs;
        }
        // -------------------------------------------------------
        // Frequency limit
        // -------------------------------------------------------
        //
        // A SPODE takes part in the prediction of an instance only if the value
        // the instance gives to its superparent appears in at least this many
        // training instances (Webb et al. 2005; -F in Weka). With no SPODE
        // left, the prediction is naive Bayes. 0, the default of the engine,
        // is no limit. It is kept across fits and can be changed after one.
        //
        void setMinFrequency(long minFrequency)
        {
            if (minFrequency < 0) {
                throw std::invalid_argument("Xaode: the frequency limit must not be negative");
            }
            minFrequency_ = minFrequency;
        }
        long getMinFrequency() const
        {
            return minFrequency_;
        }
        void normalize(std::vector<double>& probs) const
        {
            double sum = std::accumulate(probs.begin(), probs.end(), 0.0);
            if (std::isnan(sum)) {
                throw std::runtime_error("Can't normalize array. Sum is NaN.");
            }
            if (sum == 0) {
                return;
            }
            for (int i = 0; i < (int)probs.size(); i++) {
                probs[i] /= sum;
            }
        }
        // Returns current mode: INIT, COUNTS or PROBS
        MatrixState state() const
        {
            return matrixState_;
        }
        int statesClass() const
        {
            return statesClass_;
        }
        int nFeatures() const
        {
            return nFeatures_;
        }
        // Cells of the probability tables of the SPODEs that vote (active
        // parents), with the formula of XSpode::cellsOfSpode. states_ carries the
        // class cardinality in its last position, which is left out of the sum.
        long getNumberOfStates() const
        {
            long cells = 0;
            for (int sp : active_parents) {
                long ksp = states_[sp], children = 0;
                for (int f = 0; f < nFeatures_; ++f) {
                    if (f != sp) children += states_[f];
                }
                cells += statesClass_ + statesClass_ * ksp + statesClass_ * ksp * children;
            }
            return cells;
        }
        int getNumberOfEdges() const
        {
            return nFeatures_ * (2 * nFeatures_ - 1);
        }
        int getNumberOfNodes() const
        {
            return (nFeatures_ + 1) * nFeatures_;
        }
        void add_active_parent(int active_parent)
        {
            active_parents.push_back(active_parent);
        }
        void remove_last_parent()
        {
            active_parents.pop_back();
        }

    private:
        // -----------
        // MEMBER DATA
        // -----------
        std::vector<int> states_;            // [states_feat0, ..., states_feat(n-1), statesClass_]
        std::vector<std::string> features_;  // feature names, for error messages
        int nFeatures_;
        int statesClass_;

        // data_ means p(child=sj | c, superparent= si) after normalization.
        // But in COUNTS mode, it accumulates raw counts.
        std::vector<size_t> pairOffset_;
        // data_ stores log p(child=sj | c, superparent=si) for each pair (i<j).
        std::vector<double> data_;
        // dataOpp_ stores log p(superparent=si | c, child=sj) for each pair (i<j).
        std::vector<double> dataOpp_;

        // classCounts_[c]
        std::vector<double> classCounts_;
        std::vector<double> classPriors_;       // => p(c)

        // For p(x_i=si| c), we store counts in classFeatureCounts_ => offset by featureClassOffset_[i]
        std::vector<int> featureClassOffset_;
        std::vector<double> classFeatureCounts_;
        // The root of every SPODE in logarithms: log p(c) + log p(x_i=si | c),
        // or log p(c, x_i=si) with the m-estimate
        std::vector<double> classFeatureProbs_;

        MatrixState matrixState_;

        bayesnet::Smoothing smoothing_;
        // Sum of the weights of the training instances: the pseudocount is stated in
        // instances and an instance is worth weightSum_ / m
        double weightSum_ = 0.0;
        // log p(x_i=si | c) of naive Bayes, the answer without valid superparents
        std::vector<double> naiveBayesLogs_;
        // Training instances with x_i=si, and the limit under which the SPODE
        // of that value does not take part in a prediction (0: no limit)
        std::vector<long> valueFrequency_;
        long minFrequency_ = 0;
        // The root tables are estimated as joints p(c, x_i) (m-estimate)
        bool jointRoot_ = false;
        int numInstances_ = 0;
        std::vector<int> active_parents;
    };
}
#endif // XAODE_H