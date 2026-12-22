#pragma once

#include "../mpi/base_blacs.h"
#include <array>
#include <complex>
#include <vector>

namespace librpa_int
{
// Private to one synchronous standalone Gamma optical preparation. BLACS
// source and destination both use the SCF eigenvector descriptor.
struct GammaOptics
{
    using Z = std::complex<double>;
    const ArrayDesc &layout;
    std::array<std::vector<Z>, 11> model; // H, S, then (dH, dS, r) per axis
    std::array<std::vector<Z>, 3> upper;
    double hermiticity = 0.;

    explicit GammaOptics(const ArrayDesc &d) : layout(d) {}
    std::size_t size() const { return std::size_t(layout.lld()) * layout.n_loc(); }

    static GammaOptics *active();
    struct Scope
    {
        explicit Scope(GammaOptics &data);
        Scope(const Scope &) = delete;
        Scope &operator=(const Scope &) = delete;
        ~Scope();
    };
};
}
