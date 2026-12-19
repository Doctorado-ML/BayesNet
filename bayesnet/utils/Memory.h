// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************
#ifndef BAYESNET_MEMORY_H
#define BAYESNET_MEMORY_H
#include <unistd.h>
#include <cstddef>
#include <cstdio>
#include <string>

namespace bayesnet {
    // Physical memory of the machine, in bytes; 0 if it cannot be known. It is
    // the whole of it, not what is free, nor what a cgroup (Slurm) leaves to
    // the process: a model over it cannot be fitted here whatever else runs.
    inline size_t physicalMemory()
    {
        const long pages = sysconf(_SC_PHYS_PAGES);
        const long pageSize = sysconf(_SC_PAGESIZE);
        if (pages <= 0 || pageSize <= 0) {
            return 0;
        }
        return static_cast<size_t>(pages) * static_cast<size_t>(pageSize);
    }
    // "25.61 GiB", or "1.23 MiB" under 1 GiB
    inline std::string memoryText(size_t bytes)
    {
        const double gib = static_cast<double>(bytes) / static_cast<double>(size_t(1) << 30);
        char buffer[48];
        if (gib >= 1.0) {
            std::snprintf(buffer, sizeof(buffer), "%.2f GiB", gib);
        } else {
            std::snprintf(buffer, sizeof(buffer), "%.2f MiB", gib * 1024.0);
        }
        return buffer;
    }
}
#endif // BAYESNET_MEMORY_H
