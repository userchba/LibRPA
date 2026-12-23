#pragma once
// Dense reference for the native velocity at one k point.
#include <array>
#include <cmath>
#include <vector>

#include "../math/localized_operator.h"
#include "../math/matrix3.h"

namespace librpa_test
{
using librpa_int::cplxdb;
using librpa_int::LocalizedMatrix;
using librpa_int::Matz;

// Independent real-space supports. H is complete; S and r use their upper triangle.
struct LocalizedAoOperators
{
    int dimension = 0;
    LocalizedMatrix overlap;
    std::array<LocalizedMatrix, 3> position;
};

// Bloch sum with exp(+i 2 pi k.R), or its derivative along one Cartesian axis of k.
inline Matz fourier(const LocalizedMatrix &blocks, const librpa_int::Vector3_Order<double> &k,
                    const int n, const librpa_int::Matrix3 &lattice, const int derivative = -1)
{
    Matz result(n, n, librpa_int::MAJOR::ROW);
    for (const auto &[r, block] : blocks)
    {
        const double distance[3] = {r.x * lattice.e11 + r.y * lattice.e21 + r.z * lattice.e31,
                                    r.x * lattice.e12 + r.y * lattice.e22 + r.z * lattice.e32,
                                    r.x * lattice.e13 + r.y * lattice.e23 + r.z * lattice.e33};
        cplxdb weight = librpa_int::localized_operator::phase(k, r);
        if (derivative >= 0) weight *= cplxdb(0.0, distance[derivative]);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) result(i, j) += weight * block(i, j);
    }
    return result;
}

inline Matz complete_hermitian_upper(Matz upper)
{
    for (int i = 0; i < upper.nr(); ++i)
    {
        upper(i, i) = upper(i, i).real();
        for (int j = i + 1; j < upper.nc(); ++j) upper(j, i) = std::conj(upper(i, j));
    }
    return upper;
}

// Velocity of the states C (AO rows, band columns) with the energies E, in Ha Bohr:
// v_ij = <i| dH - E_i dS + i (E_i - E_j) r |j> for i <= j, completed to a Hermitian
// matrix. For i >= j the position operator is r_ij = conj(r_ji + i dS_ji).
inline std::array<Matz, 3> dense_velocity(const LocalizedMatrix &hamiltonian,
                                          const LocalizedAoOperators &operators,
                                          const librpa_int::Vector3_Order<double> &k,
                                          const librpa_int::Matrix3 &lattice,
                                          const std::vector<double> &energies, const Matz &c)
{
    const int n = operators.dimension;
    const Matz c_dagger = transpose(c, true);
    std::array<Matz, 3> velocity;
    for (int axis = 0; axis < 3; ++axis)
    {
        const Matz ds = complete_hermitian_upper(fourier(operators.overlap, k, n, lattice, axis));
        Matz r = fourier(operators.position[axis], k, n, lattice);
        for (int i = 0; i < n; ++i)
            for (int j = i; j < n; ++j) r(j, i) = std::conj(r(i, j) + cplxdb(0.0, 1.0) * ds(i, j));
        const Matz dh_band = c_dagger * fourier(hamiltonian, k, n, lattice, axis) * c;
        const Matz ds_band = c_dagger * ds * c;
        const Matz r_band = c_dagger * r * c;
        Matz v(n, n, librpa_int::MAJOR::ROW);
        for (int i = 0; i < n; ++i)
            for (int j = i; j < n; ++j)
                v(i, j) = dh_band(i, j) - energies[i] * ds_band(i, j) +
                          cplxdb(0.0, energies[i] - energies[j]) * r_band(i, j);
        velocity[axis] = complete_hermitian_upper(v);
    }
    return velocity;
}
}  // namespace librpa_test
