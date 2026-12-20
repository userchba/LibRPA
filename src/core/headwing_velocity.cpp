#include "headwing_velocity.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../utils/constants.h"

namespace librpa_int
{
namespace
{
using localized_operator::maximum_entry;
using localized_operator::zero_matrix;

using FourierVelocityModel = LocalizedVelocityModel;

constexpr int tile = 64;

// One pass per output row over the blocks: the Bloch sum and, when requested, its
// three Cartesian k derivatives. Each element adds the blocks in map order with
// the weights fourier() uses, so the sums are the same.
void bloch_sum(const LocalizedMatrix& blocks, const Vector3_Order<double>& k, const int n,
               const Matrix3& lattice, Matz& value, std::array<Matz, 3>* derivatives)
{
    struct Term
    {
        const cplxdb* data;
        std::size_t row_stride, column_stride;
        cplxdb weight;
        std::array<cplxdb, 3> derivative_weight;
    };
    std::vector<Term> terms;
    for (const auto& [r, matrix] : blocks)
    {
        if (matrix.nr() != n || matrix.nc() != n)
            throw std::invalid_argument("Localized operator basis dimensions differ");
        Term term;
        term.data = matrix.ptr();
        term.row_stride = matrix.is_row_major() ? n : 1;
        term.column_stride = matrix.is_row_major() ? 1 : n;
        term.weight = localized_operator::phase(k, r);
        const std::array<double, 3> distance{
            r.x * lattice.e11 + r.y * lattice.e21 + r.z * lattice.e31,
            r.x * lattice.e12 + r.y * lattice.e22 + r.z * lattice.e32,
            r.x * lattice.e13 + r.y * lattice.e23 + r.z * lattice.e33};
        for (int a = 0; a < 3; ++a)
        {
            term.derivative_weight[a] = term.weight;
            term.derivative_weight[a] *= cplxdb(0.0, distance[a]);
        }
        terms.push_back(term);
    }
    value = zero_matrix(n);
    std::array<cplxdb*, 3> d{};
    if (derivatives)
        for (int a = 0; a < 3; ++a)
        {
            (*derivatives)[a] = zero_matrix(n);
            d[a] = (*derivatives)[a].ptr();
        }
    cplxdb* v = value.ptr();
    int non_finite = 0;
#pragma omp parallel for schedule(static) reduction(max : non_finite)
    for (int i = 0; i < n; ++i)
    {
        const std::size_t row = static_cast<std::size_t>(i) * n;
        for (const auto& term : terms)
        {
            const cplxdb* source = term.data + i * term.row_stride;
            for (int j = 0; j < n; ++j)
            {
                const cplxdb m = source[j * term.column_stride];
                if (!std::isfinite(m.real()) || !std::isfinite(m.imag())) non_finite = 1;
                v[row + j] += term.weight * m;
            }
            if (derivatives)
                for (int a = 0; a < 3; ++a)
                    for (int j = 0; j < n; ++j)
                        d[a][row + j] += term.derivative_weight[a] * source[j * term.column_stride];
        }
    }
    if (non_finite) throw std::runtime_error("Localized operator contains non-finite matrix data");
}

// complete_hermitian_upper on a row-major matrix, in place, by cache tiles.
void complete_upper_in_place(Matz& m)
{
    const int n = m.nr();
    cplxdb* p = m.ptr();
#pragma omp parallel for schedule(dynamic)
    for (int jb = 0; jb < n; jb += tile)
        for (int ib = 0; ib <= jb; ib += tile)
            for (int i = ib; i < std::min(ib + tile, n); ++i)
                for (int j = std::max(jb, i); j < std::min(jb + tile, n); ++j)
                {
                    const std::size_t upper = static_cast<std::size_t>(i) * n + j;
                    if (i == j)
                        p[upper] = p[upper].real();
                    else
                        p[static_cast<std::size_t>(j) * n + i] = std::conj(p[upper]);
                }
}

// r(i, j) = conj(raw_r(j, i) + i dS(j, i)) for i >= j, with the completed dS; the
// strict upper triangle of r keeps its raw value. Row-major, in place.
void complete_position_in_place(Matz& r, const Matz& overlap_derivative)
{
    const int n = r.nr();
    cplxdb* p = r.ptr();
    const cplxdb* ds = overlap_derivative.ptr();
#pragma omp parallel for schedule(dynamic)
    for (int jb = 0; jb < n; jb += tile)
        for (int ib = 0; ib <= jb; ib += tile)
            for (int i = ib; i < std::min(ib + tile, n); ++i)
                for (int j = std::max(jb, i); j < std::min(jb + tile, n); ++j)
                {
                    // (i, j) is on or above the diagonal; it feeds the transposed entry.
                    const std::size_t upper = static_cast<std::size_t>(i) * n + j;
                    p[static_cast<std::size_t>(j) * n + i] =
                        std::conj(p[upper] + cplxdb(0.0, 1.0) * ds[upper]);
                }
}

FourierVelocityModel fourier_velocity_model(const LocalizedMatrix& hamiltonian,
                                            const HeadwingAoOperators& operators,
                                            const Vector3_Order<double>& k, const Matrix3& lattice)
{
    const int n = operators.dimension;
    if (n <= 0 || hamiltonian.empty() || operators.overlap.empty())
        throw std::invalid_argument("Localized velocity requires a nonempty square H/S model");
    const std::array<double, 12> coordinates{k.x,         k.y,         k.z,         lattice.e11,
                                             lattice.e12, lattice.e13, lattice.e21, lattice.e22,
                                             lattice.e23, lattice.e31, lattice.e32, lattice.e33};
    for (const double value : coordinates)
        if (!std::isfinite(value))
            throw std::invalid_argument("Localized velocity requires finite k and lattice vectors");
    FourierVelocityModel result;
    bloch_sum(hamiltonian, k, n, lattice, result.hamiltonian, &result.hamiltonian_derivative);
    bloch_sum(operators.overlap, k, n, lattice, result.overlap, &result.overlap_derivative);
    complete_upper_in_place(result.overlap);
    for (int a = 0; a < 3; ++a)
    {
        complete_upper_in_place(result.overlap_derivative[a]);
        bloch_sum(operators.position[a], k, n, lattice, result.position[a], nullptr);
        complete_position_in_place(result.position[a], result.overlap_derivative[a]);
    }
    return result;
}

LocalizedVelocityResult project_velocity(const FourierVelocityModel& model,
                                         const std::vector<double>& eigenvalues,
                                         const Matz& coefficients)
{
    const int n = model.hamiltonian.nr();
    if (static_cast<int>(eigenvalues.size()) != n || coefficients.nr() != n ||
        coefficients.nc() != n)
        throw std::invalid_argument("Localized velocity requires complete matching E/C dimensions");
    for (const double energy : eigenvalues)
        if (!std::isfinite(energy))
            throw std::invalid_argument("Localized velocity contains a non-finite eigenvalue");
    maximum_entry(coefficients);
    LocalizedVelocityResult result;
    result.eigenvalues_ha = eigenvalues;
    result.ket_coefficients = coefficients.copy();
    result.ket_coefficients.swap_to_row_major();
    result.overlap = model.overlap.copy();
    const Matz& u = result.ket_coefficients;
    const Matz ud = transpose(u, true);
    Matz metric = ud * model.overlap * u;
    for (int i = 0; i < n; ++i) metric(i, i) -= 1.0;
    result.metric_residual = maximum_entry(metric);
    Matz state_h = ud * model.hamiltonian * u;
    for (int i = 0; i < n; ++i) state_h(i, i) -= eigenvalues[i];
    result.hamiltonian_frame_residual_ha = maximum_entry(state_h);
    result.hamiltonian_hermiticity_residual_ha =
        maximum_entry(model.hamiltonian - transpose(model.hamiltonian, true));
    for (int a = 0; a < 3; ++a)
    {
        const Matz dh = ud * model.hamiltonian_derivative[a] * u;
        const Matz ds = ud * model.overlap_derivative[a] * u;
        const Matz r = ud * model.position[a] * u;
        Matz v = zero_matrix(n);
        for (int i = 0; i < n; ++i)
            for (int j = i; j < n; ++j)
            {
                const cplxdb value = localized_velocity_entry(dh(i, j), ds(i, j), r(i, j),
                                                              eigenvalues[i], eigenvalues[j]);
                if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
                    throw std::runtime_error("Localized velocity contains non-finite values");
                if (i == j)
                    result.velocity_upper_diagonal_imaginary_ha_bohr = std::max(
                        result.velocity_upper_diagonal_imaginary_ha_bohr, std::abs(value.imag()));
                v(i, j) = i == j ? cplxdb(value.real(), 0.0) : value;
                v(j, i) = std::conj(v(i, j));
            }
        result.velocity_ha_bohr[a] = std::move(v);
    }
    // Retain the existing live-path gates. The Hermiticity residual is reported
    // independently; an inconsistent full H also enters the eigenframe check.
    if (result.metric_residual > 1e-6 || result.hamiltonian_frame_residual_ha > 1e-4 / HA2EV ||
        result.velocity_upper_diagonal_imaginary_ha_bohr > 1e-8)
    {
        std::ostringstream message;
        message << std::scientific
                << "Localized velocity check failed: metric=" << result.metric_residual
                << " frame_Ha=" << result.hamiltonian_frame_residual_ha
                << " diagonal_imag_HaBohr=" << result.velocity_upper_diagonal_imaginary_ha_bohr;
        throw std::runtime_error(message.str());
    }
    return result;
}

}  // namespace

LocalizedVelocityModel build_localized_velocity_model(
    const LocalizedMatrix& hamiltonian, const HeadwingAoOperators& operators,
    const Vector3_Order<double>& kpoint_fractional, const Matrix3& lattice_bohr)
{
    return fourier_velocity_model(hamiltonian, operators, kpoint_fractional, lattice_bohr);
}

LocalizedVelocityResult compute_localized_velocity_in_frame(
    const LocalizedMatrix& hamiltonian, const HeadwingAoOperators& operators,
    const Vector3_Order<double>& kpoint_fractional, const Matrix3& lattice_bohr,
    const std::vector<double>& eigenvalues_ha, const Matz& ket_coefficients)
{
    return project_velocity(
        fourier_velocity_model(hamiltonian, operators, kpoint_fractional, lattice_bohr),
        eigenvalues_ha, ket_coefficients);
}

}  // namespace librpa_int
