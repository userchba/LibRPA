#pragma once

#include <mpi.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <string_view>

namespace librpa_int::soc_tr
{

// Internal opt-in. An inconsistent setting must leave all ranks on the full path.
inline bool requested(MPI_Comm comm, bool eligible)
{
    const char *s = std::getenv("LIBRPA_SOC_TR_REUSE");
    int enabled = eligible && s && std::string_view(s) == "1";
    MPI_Allreduce(MPI_IN_PLACE, &enabled, 1, MPI_INT, MPI_MIN, comm);
    return enabled != 0;
}

// Check the actual local G(R,tau), not a spin label, degeneracy or a single
// sample. A different support/placement, a non-finite element or one broken
// partner on any rank invalidates the reuse for this pair of channels.
struct Residual
{
    double error = 0;
    double scale = 0;

    void add(std::complex<double> a, std::complex<double> b)
    {
        const double diff = std::abs(a - b);
        if (!std::isfinite(diff)) error = 1;
        else error = std::max(error, diff);
        scale = std::max(scale, std::abs(a));
    }

    bool fits() const
    {
        return std::isfinite(scale) && error <= 1e-10 && error <= 1e-8 * scale;
    }
};

template<class Blocks>
Residual compare(const Blocks &upper, const Blocks &lower, double sign)
{
    if (upper.size() != lower.size()) return {1, 0};
    Residual r;
    for (const auto &[i, row] : upper)
    {
        const auto other = lower.find(i);
        if (other == lower.end() || other->second.size() != row.size()) return {1, 0};
        for (const auto &[jr, a] : row)
        {
            const auto it = other->second.find(jr);
            if (it == other->second.end()) return {1, 0};
            const auto &b = it->second;
            if (a.shape.size() != b.shape.size() ||
                !std::equal(a.shape.begin(), a.shape.end(), b.shape.begin()) ||
                !a.data || !b.data || a.data->size() != b.data->size()) return {1, 0};
            for (std::size_t k = 0; k < a.data->size(); ++k)
                r.add((*b.data)[k], sign * std::conj((*a.data)[k]));
        }
    }
    return r;
}

inline bool agree(MPI_Comm comm, Residual a, Residual b = {})
{
    std::array<double, 4> values{a.error, a.scale, b.error, b.scale};
    MPI_Allreduce(MPI_IN_PLACE, values.data(), 4, MPI_DOUBLE, MPI_MAX, comm);
    return Residual{values[0], values[1]}.fits() && Residual{values[2], values[3]}.fits();
}

// W must be real in the time and cell representation, before the frequency
// transform. An arbitrary complex screened interaction cannot be conjugated.
template<class Blocks>
bool real_interaction(MPI_Comm comm, const Blocks &w)
{
    Residual r;
    for (const auto &row : w)
        for (const auto &item : row.second)
        {
            const auto &tile = item.second;
            if (!tile.data) r.error = 1;
            else for (const auto &v : *tile.data) r.add(v, v.real());
        }
    return agree(comm, r);
}

// Theta maps 00 to 11 with a plus and 01 to 10 with a minus. RI tensors
// share storage on copy. A separate buffer is needed for joint SU(2) restore.
template<class Blocks>
Blocks partner(const Blocks &source, double sign)
{
    Blocks result;
    for (const auto &[i, row] : source)
        for (const auto &[jr, a] : row)
        {
            auto &b = result[i].try_emplace(jr, a.shape).first->second;
            for (std::size_t k = 0; k < a.data->size(); ++k)
                (*b.data)[k] = sign * std::conj((*a.data)[k]);
        }
    return result;
}

template<class Blocks>
void sum_bubble_partners(Blocks &source)
{
    // Both G factors acquire the same sign. C is real, hence the partner
    // bubble is just the complex conjugate of this one, also for 01/10.
    for (auto &row : source)
        for (auto &item : row.second)
            for (auto &v : *item.second.data) v = 2.0 * v.real();
}

// A rank may own no blocks. Both channels must have exactly the same
// placement before we add locally, including on otherwise idle ranks.
template<class Blocks>
bool combine_bubbles(MPI_Comm comm, Blocks &first, const Blocks &second)
{
    const auto compatible = [&]() {
        if (first.size() != second.size()) return false;
        for (const auto &[i, row] : first)
        {
            const auto other = second.find(i);
            if (other == second.end() || other->second.size() != row.size()) return false;
            for (const auto &[jr, a] : row)
            {
                const auto it = other->second.find(jr);
                if (it == other->second.end()) return false;
                const auto &b = it->second;
                if (a.shape.size() != b.shape.size() ||
                    !std::equal(a.shape.begin(), a.shape.end(), b.shape.begin()) ||
                    !a.data || !b.data || a.data->size() != b.data->size()) return false;
            }
        }
        return true;
    };
    int ok = compatible();
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm);
    if (!ok) return false;

    for (auto &[i, row] : first)
        for (auto &[jr, a] : row)
            a += second.at(i).at(jr);
    return true;
}

} // namespace librpa_int::soc_tr
