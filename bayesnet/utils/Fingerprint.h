// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************
// Fingerprint of a training set: a number that is the same for the same data
// on every platform and with every compiler, and another one as soon as a
// value, a label, the order of the instances or the shape changes.
//
// It is FNV-1a of 64 bits (offset 14695981039346656037, prime 1099511628211)
// over these bytes, in this order and little endian whatever the machine:
//
//   the number of features and the number of instances, 8 bytes each
//   every value of X, feature by feature, 4 bytes each
//   every label, 4 bytes each
//
// Not std::hash, which every standard library computes in its own way.
//
// The boosting ensembles combine it with their seed to shuffle with
// order = "rand": every fold has another training set and so another
// permutation.

#ifndef FINGERPRINT_H
#define FINGERPRINT_H
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <torch/torch.h>

namespace bayesnet {
    class Fnv1a64 {
    public:
        void add32(int32_t value)
        {
            const auto v = static_cast<uint32_t>(value);
            for (int i = 0; i < 4; ++i) addByte(static_cast<unsigned char>(v >> (8 * i)));
        }
        void add64(uint64_t value)
        {
            for (int i = 0; i < 8; ++i) addByte(static_cast<unsigned char>(value >> (8 * i)));
        }
        uint64_t value() const { return hash_; }
    private:
        void addByte(unsigned char byte)
        {
            hash_ ^= byte;
            hash_ *= 1099511628211ULL;
        }
        uint64_t hash_ = 14695981039346656037ULL;
    };
    // X holds one vector per feature, all of them as long as y
    inline uint64_t fingerprint(const std::vector<std::vector<int>>& X, const std::vector<int>& y)
    {
        Fnv1a64 hash;
        hash.add64(X.size());
        hash.add64(y.size());
        for (const auto& feature : X) {
            if (feature.size() != y.size()) {
                throw std::invalid_argument("fingerprint: every feature must have as many values as there are labels");
            }
            for (int value : feature) hash.add32(value);
        }
        for (int label : y) hash.add32(label);
        return hash.value();
    }
    // The dataset that a classifier keeps: a tensor of integers with a row
    // per feature and the labels in the last row. The same value as with
    // vectors, whatever the integer type of the tensor
    inline uint64_t fingerprint(const torch::Tensor& dataset)
    {
        if (dataset.dim() != 2 || dataset.size(0) < 1 || torch::is_floating_point(dataset) || dataset.is_complex()
            || dataset.scalar_type() == torch::kBool) {
            throw std::invalid_argument("fingerprint: the dataset must be a tensor of integers with a row per feature and the labels last");
        }
        const auto data = dataset.to(torch::kCPU, torch::kInt32).contiguous();
        const int64_t rows = data.size(0), instances = data.size(1);
        const int32_t* values = data.data_ptr<int32_t>();
        Fnv1a64 hash;
        hash.add64(static_cast<uint64_t>(rows - 1));
        hash.add64(static_cast<uint64_t>(instances));
        for (int64_t i = 0; i < rows * instances; ++i) hash.add32(values[i]);
        return hash.value();
    }
    // Seed to shuffle with order = "rand": the seed given, combined with the
    // fingerprint of the training data. FNV-1a over the 8 bytes of the seed
    // and the 8 of the fingerprint, folded to the 32 bits that std::mt19937
    // takes.
    inline uint32_t randomOrderSeed(uint64_t seed, uint64_t fingerprintOfData)
    {
        Fnv1a64 hash;
        hash.add64(seed);
        hash.add64(fingerprintOfData);
        const uint64_t value = hash.value();
        return static_cast<uint32_t>(value ^ (value >> 32));
    }
}
#endif // FINGERPRINT_H
