#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "../core/qsgw/fixed_basis.h"
#include "distributed_states.h"

using librpa_int::ComplexMatrix;
using librpa_int::cplxdb;
using librpa_int::Matz;
using librpa_int::MeanField;
using librpa_int::SpinKMatrixMap;
using librpa_int::qsgw::ScopedReferenceEigenvectors;
using librpa_test::DistributedStates;
using VelocityMatrix = librpa_int::velocity_matrix_t;

namespace
{

void assert_close(const cplxdb actual, const cplxdb expected, const double tolerance = 1.0e-12)
{
    assert(std::abs(actual - expected) < tolerance);
}

// The next functions distribute complete input and collect the result.
SpinKMatrixMap diagonalize_in_reference_basis(MeanField& live, const MeanField& reference,
                                              const SpinKMatrixMap& hamiltonian,
                                              const std::string& eigensolver = "scalapack")
{
    const DistributedStates states(reference);
    MeanField local = states.distribute(live);
    const auto unitary = librpa_int::qsgw::diagonalize_in_reference_basis(
        states.layout, local, states.distribute(reference), states.distribute(hamiltonian),
        eigensolver);
    live = states.collect(local);
    return states.collect(unitary);
}

SpinKMatrixMap reference_basis_rotation(const MeanField& live, const MeanField& reference)
{
    const DistributedStates states(reference);
    return states.collect(librpa_int::qsgw::reference_basis_rotation(
        states.layout, states.distribute(live), states.distribute(reference)));
}

void align_velocity_to_reference(const MeanField& source, const MeanField& reference,
                                 VelocityMatrix& velocity)
{
    const DistributedStates states(reference);
    auto local = states.distribute(velocity);
    librpa_int::qsgw::align_velocity_to_reference(states.layout, states.distribute(source),
                                                  states.distribute(reference), local);
    velocity = states.collect(local);
}

template <typename Function>
bool throws(const Function& function)
{
    try
    {
        function();
    }
    catch (const std::exception&)
    {
        return true;
    }
    return false;
}

void assert_meanfield_equal(const MeanField& actual, const MeanField& expected)
{
    assert(actual.get_n_spins() == expected.get_n_spins());
    assert(actual.get_n_kpoints() == expected.get_n_kpoints());
    assert(actual.get_n_bands() == expected.get_n_bands());
    assert(actual.get_n_aos() == expected.get_n_aos());
    assert(actual.get_n_spinor() == expected.get_n_spinor());
    assert_close(actual.get_efermi(), expected.get_efermi());

    for (int spin = 0; spin < actual.get_n_spins(); ++spin)
    {
        for (int kpoint = 0; kpoint < actual.get_n_kpoints(); ++kpoint)
        {
            for (int band = 0; band < actual.get_n_bands(); ++band)
            {
                assert_close(actual.get_eigenvals()[spin](kpoint, band),
                             expected.get_eigenvals()[spin](kpoint, band));
                assert_close(actual.get_weight()[spin](kpoint, band),
                             expected.get_weight()[spin](kpoint, band));
            }
            for (int spinor = 0; spinor < actual.get_n_spinor(); ++spinor)
            {
                const auto& actual_wfc = actual.get_eigenvectors().at(spin).at(spinor).at(kpoint);
                const auto& expected_wfc =
                    expected.get_eigenvectors().at(spin).at(spinor).at(kpoint);
                assert(actual_wfc.nr == expected_wfc.nr);
                assert(actual_wfc.nc == expected_wfc.nc);
                for (int row = 0; row < actual_wfc.nr; ++row)
                {
                    for (int column = 0; column < actual_wfc.nc; ++column)
                    {
                        assert_close(actual_wfc(row, column), expected_wfc(row, column));
                    }
                }
            }
        }
    }
}

void assert_velocity_equal(const VelocityMatrix& actual, const VelocityMatrix& expected)
{
    assert(actual.size() == expected.size());
    for (std::size_t spin = 0; spin < actual.size(); ++spin)
    {
        assert(actual[spin].size() == expected[spin].size());
        for (std::size_t kpoint = 0; kpoint < actual[spin].size(); ++kpoint)
        {
            assert(actual[spin][kpoint].size() == expected[spin][kpoint].size());
            for (std::size_t direction = 0; direction < actual[spin][kpoint].size(); ++direction)
            {
                const auto& actual_matrix = actual[spin][kpoint][direction];
                const auto& expected_matrix = expected[spin][kpoint][direction];
                assert(actual_matrix.nr == expected_matrix.nr);
                assert(actual_matrix.nc == expected_matrix.nc);
                for (int row = 0; row < actual_matrix.nr; ++row)
                {
                    for (int column = 0; column < actual_matrix.nc; ++column)
                    {
                        assert_close(actual_matrix(row, column), expected_matrix(row, column));
                    }
                }
            }
        }
    }
}

Matz collect_wfc_rows(const MeanField& meanfield)
{
    Matz output(meanfield.get_n_bands(), meanfield.get_n_aos() * meanfield.get_n_spinor(),
                librpa_int::MAJOR::COL);
    for (int band = 0; band < meanfield.get_n_bands(); ++band)
    {
        for (int spinor = 0; spinor < meanfield.get_n_spinor(); ++spinor)
        {
            const auto& block = meanfield.get_eigenvectors().at(0).at(spinor).at(0);
            for (int ao = 0; ao < meanfield.get_n_aos(); ++ao)
            {
                output(band, ao * meanfield.get_n_spinor() + spinor) = block(band, ao);
            }
        }
    }
    return output;
}

void initialize_identity_wfc(MeanField& meanfield, const int kpoint = 0)
{
    ComplexMatrix identity(2, 2);
    identity(0, 0) = 1.0;
    identity(1, 1) = 1.0;
    meanfield.get_eigenvectors()[0][0][kpoint] = identity;
}

void test_scoped_reference_eigenvectors_restores_live_state()
{
    MeanField reference(1, 1, 2, 2, 1);
    initialize_identity_wfc(reference);
    reference.get_eigenvals()[0](0, 0) = -0.5;
    reference.get_eigenvals()[0](0, 1) = 0.5;
    const MeanField reference_before = reference;

    MeanField live = reference;
    live.get_eigenvals()[0](0, 0) = -0.25;
    live.get_eigenvals()[0](0, 1) = 0.75;
    live.get_weight()[0](0, 0) = 2.0;
    live.get_efermi() = 0.125;
    auto& live_wfc = live.get_eigenvectors()[0][0][0];
    live_wfc(0, 0) = 0.0;
    live_wfc(0, 1) = 1.0;
    live_wfc(1, 0) = -1.0;
    live_wfc(1, 1) = 0.0;
    const MeanField live_before = live;

    {
        ScopedReferenceEigenvectors scope(live, reference);
        const Matz projected_wfc = collect_wfc_rows(live);
        const Matz reference_wfc = collect_wfc_rows(reference);
        for (int row = 0; row < 2; ++row)
        {
            for (int column = 0; column < 2; ++column)
            {
                assert_close(projected_wfc(row, column), reference_wfc(row, column));
            }
        }
        assert_close(live.get_eigenvals()[0](0, 0), -0.25);
        assert_close(live.get_eigenvals()[0](0, 1), 0.75);
        assert_close(live.get_weight()[0](0, 0), 2.0);
        assert_close(live.get_efermi(), 0.125);
    }
    assert_meanfield_equal(live, live_before);
    assert_meanfield_equal(reference, reference_before);
}

void test_fixed_reference_updates_live_wfc_from_mf0_each_iteration()
{
    MeanField reference(1, 1, 2, 2, 1);
    initialize_identity_wfc(reference);
    reference.get_eigenvals()[0](0, 0) = -0.5;
    reference.get_eigenvals()[0](0, 1) = 0.5;
    reference.get_weight()[0](0, 0) = 2.0;
    reference.get_efermi() = 0.25;
    const MeanField reference_before = reference;

    MeanField live = reference;
    SpinKMatrixMap hamiltonian;
    hamiltonian[0][0] = Matz(2, 2, librpa_int::MAJOR::COL);
    hamiltonian[0][0](0, 0) = 1.0;
    hamiltonian[0][0](0, 1) = cplxdb(0.0, 0.4);
    hamiltonian[0][0](1, 0) = cplxdb(0.0, -0.4);
    hamiltonian[0][0](1, 1) = 2.0;

    // The grids have no DDLA handle, so this option must not select DDLA.
    const auto result = diagonalize_in_reference_basis(live, reference, hamiltonian, "ddla");
    const Matz& unitary = result.at(0).at(0);
    const Matz unitary_transpose = transpose(unitary, false);
    const Matz unitary_dagger = transpose(unitary, true);

    // MeanField stores ket coefficients as band-by-AO rows, so a basis
    // rotation whose eigenvectors are columns of U is C_live = U^T C_0.
    const Matz expected_wfc = unitary_transpose * collect_wfc_rows(reference);
    const Matz actual_wfc = collect_wfc_rows(live);
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            assert_close(actual_wfc(row, column), expected_wfc(row, column));
        }
    }

    assert_meanfield_equal(reference, reference_before);

    // The immutable reference remains the producer basis after live updates.
    const Matz reference_after_wfc = collect_wfc_rows(reference);
    const Matz reference_before_wfc = collect_wfc_rows(reference_before);
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            assert_close(reference_after_wfc(row, column), reference_before_wfc(row, column));
        }
    }

    const Matz diagonal = unitary_dagger * hamiltonian.at(0).at(0) * unitary;
    assert_close(diagonal(0, 1), 0.0);
    assert_close(diagonal(1, 0), 0.0);
    assert_close(live.get_eigenvals()[0](0, 0), diagonal(0, 0).real());
    assert_close(live.get_eigenvals()[0](0, 1), diagonal(1, 1).real());

    // A restart may carry independent complex phases. Recover its actual
    // saved gauge rather than choosing new eigenvectors of the Hamiltonian.
    MeanField phased_live = live;
    const cplxdb phases[2] = {std::polar(1.0, 0.37), std::polar(1.0, -0.61)};
    auto& phased_wfc = phased_live.get_eigenvectors()[0][0][0];
    for (int row = 0; row < 2; ++row)
        for (int column = 0; column < 2; ++column) phased_wfc(row, column) *= phases[row];
    const auto recovered = reference_basis_rotation(phased_live, reference);
    for (int row = 0; row < 2; ++row)
        for (int column = 0; column < 2; ++column)
            assert_close(recovered.at(0).at(0)(row, column), unitary(row, column) * phases[column]);
    const Matz recovered_diagonal =
        transpose(recovered.at(0).at(0), true) * hamiltonian.at(0).at(0) * recovered.at(0).at(0);
    assert_close(recovered_diagonal(0, 0), diagonal(0, 0));
    assert_close(recovered_diagonal(1, 1), diagonal(1, 1));

    // A second iteration must rotate directly from the immutable reference,
    // not compound the first iteration's live wavefunction.
    hamiltonian[0][0](0, 0) = 2.0;
    hamiltonian[0][0](0, 1) = cplxdb(0.3, 0.2);
    hamiltonian[0][0](1, 0) = cplxdb(0.3, -0.2);
    hamiltonian[0][0](1, 1) = 0.5;

    const auto second_result = diagonalize_in_reference_basis(live, reference, hamiltonian);
    const Matz& second_unitary = second_result.at(0).at(0);
    const Matz second_unitary_transpose = transpose(second_unitary, false);
    const Matz second_unitary_dagger = transpose(second_unitary, true);
    const Matz second_expected_wfc = second_unitary_transpose * collect_wfc_rows(reference);
    const Matz second_actual_wfc = collect_wfc_rows(live);
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            assert_close(second_actual_wfc(row, column), second_expected_wfc(row, column));
        }
    }

    const Matz second_diagonal = second_unitary_dagger * hamiltonian.at(0).at(0) * second_unitary;
    assert_close(second_diagonal(0, 1), 0.0);
    assert_close(second_diagonal(1, 0), 0.0);
    assert_close(live.get_eigenvals()[0](0, 0), second_diagonal(0, 0).real());
    assert_close(live.get_eigenvals()[0](0, 1), second_diagonal(1, 1).real());

    const Matz reference_after_second = collect_wfc_rows(reference);
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            assert_close(reference_after_second(row, column), reference_before_wfc(row, column));
        }
    }
    assert_meanfield_equal(reference, reference_before);
    assert_close(live.get_weight()[0](0, 0), 2.0);
    assert_close(live.get_weight()[0](0, 1), 0.0);
    assert_close(live.get_efermi(), 0.25);
}

void test_velocity_basis_unitary_is_aligned_to_fixed_reference()
{
    MeanField reference(1, 1, 2, 2, 1);
    initialize_identity_wfc(reference);
    MeanField source_basis = reference;
    const std::vector<cplxdb> phases{cplxdb(0.0, 1.0), cplxdb(0.6, -0.8)};
    for (int band = 0; band < 2; ++band)
    {
        for (int ao = 0; ao < 2; ++ao)
        {
            source_basis.get_eigenvectors()[0][0][0](band, ao) *=
                phases[static_cast<std::size_t>(band)];
        }
    }

    VelocityMatrix reference_velocity;
    initialize_velocity_matrix(reference_velocity, 1, 1, 2);
    reference_velocity[0][0][0](0, 0) = 1.0;
    reference_velocity[0][0][0](0, 1) = cplxdb(0.2, 0.3);
    reference_velocity[0][0][0](1, 0) = cplxdb(0.2, -0.3);
    reference_velocity[0][0][0](1, 1) = -0.5;
    reference_velocity[0][0][1](0, 1) = cplxdb(-0.4, 0.1);
    reference_velocity[0][0][1](1, 0) = cplxdb(-0.4, -0.1);
    reference_velocity[0][0][2](0, 0) = 0.75;
    reference_velocity[0][0][2](1, 1) = 1.25;

    VelocityMatrix source_velocity = reference_velocity;
    for (int direction = 0; direction < 3; ++direction)
    {
        for (int row = 0; row < 2; ++row)
        {
            for (int column = 0; column < 2; ++column)
            {
                source_velocity[0][0][direction](row, column) =
                    std::conj(phases[static_cast<std::size_t>(row)]) *
                    reference_velocity[0][0][direction](row, column) *
                    phases[static_cast<std::size_t>(column)];
            }
        }
    }

    align_velocity_to_reference(source_basis, reference, source_velocity);
    assert_velocity_equal(source_velocity, reference_velocity);

    MeanField mixed_basis = reference;
    const double inverse_sqrt_two = 1.0 / std::sqrt(2.0);
    mixed_basis.get_eigenvectors()[0][0][0](0, 0) = inverse_sqrt_two;
    mixed_basis.get_eigenvectors()[0][0][0](0, 1) = inverse_sqrt_two;
    mixed_basis.get_eigenvectors()[0][0][0](1, 0) = -inverse_sqrt_two;
    mixed_basis.get_eigenvectors()[0][0][0](1, 1) = inverse_sqrt_two;

    ComplexMatrix transform(2, 2);
    transform(0, 0) = inverse_sqrt_two;
    transform(0, 1) = inverse_sqrt_two;
    transform(1, 0) = -inverse_sqrt_two;
    transform(1, 1) = inverse_sqrt_two;
    VelocityMatrix mixed_velocity = reference_velocity;
    for (int direction = 0; direction < 3; ++direction)
    {
        mixed_velocity[0][0][direction] = librpa_int::conj(transform) *
                                          reference_velocity[0][0][direction] *
                                          transpose(transform, false);
    }
    align_velocity_to_reference(mixed_basis, reference, mixed_velocity);
    assert_velocity_equal(mixed_velocity, reference_velocity);

    MeanField rounded_basis = reference;
    rounded_basis.get_eigenvectors()[0][0][0](0, 0) = 1.0 + 2.0e-10;
    rounded_basis.get_eigenvectors()[0][0][0](1, 1) = 1.0 - 1.0e-10;
    VelocityMatrix rounded_velocity = reference_velocity;
    align_velocity_to_reference(rounded_basis, reference, rounded_velocity);
    assert_velocity_equal(rounded_velocity, reference_velocity);

    // States outside the reference subspace have no rotation to it.
    MeanField other_subspace(1, 1, 1, 2, 1), one_state = other_subspace;
    ComplexMatrix first(1, 2), second(1, 2);
    first(0, 0) = 1.0;
    second(0, 1) = 1.0;
    one_state.get_eigenvectors()[0][0][0] = first;
    other_subspace.get_eigenvectors()[0][0][0] = second;
    assert(throws([&] { reference_basis_rotation(other_subspace, one_state); }));
}

// Bands, AO blocks and k points are larger than the process grid, so every rank
// has a part of a matrix that spans several blocks.
void test_distributed_diagonalization_and_velocity_rotation()
{
    constexpr int spins = 2, kpoints = 5, bands = 37, aos = 41;
    MeanField reference(spins, kpoints, bands, aos, 1);
    SpinKMatrixMap hamiltonian;
    VelocityMatrix velocity;
    initialize_velocity_matrix(velocity, spins, kpoints, bands);
    const auto number = [](const int a, const int b, const int c)
    { return std::sin(1.7 * a + 0.9 * b * b + 2.3 * c + 0.4 * a * b); };
    for (int spin = 0; spin < spins; ++spin)
        for (int k = 0; k < kpoints; ++k)
        {
            const int id = spin * kpoints + k;
            ComplexMatrix wfc(bands, aos);
            for (int band = 0; band < bands; ++band)
                for (int ao = 0; ao < aos; ++ao)
                    wfc(band, ao) = cplxdb(number(band, ao, id), number(ao, band, id + 11)) * 0.05 +
                                    (band == ao ? 1.0 : 0.0);
            reference.get_eigenvectors()[spin][0][k] = wfc;
            Matz h(bands, bands, librpa_int::MAJOR::COL);
            for (int i = 0; i < bands; ++i)
                for (int j = 0; j <= i; ++j)
                {
                    h(i, j) = i == j ? cplxdb(0.3 * i + number(i, j, id), 0.0)
                                     : cplxdb(number(i, j, id + 5), number(j, i, id + 7)) * 0.2;
                    h(j, i) = std::conj(h(i, j));
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        auto& v = velocity[spin][k][axis];
                        v(i, j) = i == j ? cplxdb(number(i, j, id + axis), 0.0)
                                         : cplxdb(number(i, j, id + axis), number(j, i, axis));
                        v(j, i) = std::conj(v(i, j));
                    }
                }
            hamiltonian[spin][k] = h;
        }

    MeanField live = reference;
    const auto unitary = diagonalize_in_reference_basis(live, reference, hamiltonian);
    const auto recovered = reference_basis_rotation(live, reference);
    // The velocity between the live states goes back to the reference states.
    VelocityMatrix rotated = velocity;
    align_velocity_to_reference(reference, live, rotated);
    VelocityMatrix restored = rotated;
    align_velocity_to_reference(live, reference, restored);
    assert_velocity_equal(restored, velocity);
    for (int spin = 0; spin < spins; ++spin)
        for (int k = 0; k < kpoints; ++k)
        {
            const Matz& u = unitary.at(spin).at(k);
            const Matz diagonal = transpose(u, true) * hamiltonian.at(spin).at(k) * u;
            const Matz identity = transpose(u, true) * u;
            Matz v(bands, bands, librpa_int::MAJOR::COL);
            for (int i = 0; i < bands; ++i)
                for (int j = 0; j < bands; ++j) v(i, j) = velocity[spin][k][1](i, j);
            const Matz expected = transpose(u, true) * v * u;
            for (int i = 0; i < bands; ++i)
            {
                if (i > 0)
                    assert(live.get_eigenvals()[spin](k, i - 1) <= live.get_eigenvals()[spin](k, i));
                for (int j = 0; j < bands; ++j)
                {
                    assert_close(identity(i, j), i == j ? 1.0 : 0.0);
                    assert_close(diagonal(i, j), i == j ? live.get_eigenvals()[spin](k, i) : 0.0,
                                 1.0e-11);
                    assert_close(recovered.at(spin).at(k)(i, j), u(i, j));
                    assert_close(rotated[spin][k][1](i, j), expected(i, j), 1.0e-11);
                }
            }
        }

    // A non-Hermitian element on one rank stops all ranks.
    hamiltonian[1][4](30, 2) += 1.0e-3;
    assert(throws([&] { diagonalize_in_reference_basis(live, reference, hamiltonian); }));
    // So does a missing block.
    const DistributedStates states(reference);
    MeanField missing = states.distribute(reference);
    if (states.layout.grid.owns_kpoint(3)) missing.get_eigenvectors()[1][0].erase(3);
    auto local = states.distribute(velocity);
    assert(throws(
        [&]
        {
            librpa_int::qsgw::align_velocity_to_reference(
                states.layout, missing, states.distribute(reference), local);
        }));
}

// Zero diagonal, and an error for a velocity that is not Hermitian.
void test_interband_preparation()
{
    const DistributedStates states(3, 5, 5);
    VelocityMatrix velocity;
    initialize_velocity_matrix(velocity, 1, 3, 5);
    for (auto& by_axis : velocity[0])
        for (auto& v : by_axis)
            for (int i = 0; i < 5; ++i)
                for (int j = 0; j < 5; ++j) v(i, j) = cplxdb(1.0 + i + j, 0.5 * (i - j));
    auto local = states.distribute(velocity);
    librpa_int::qsgw::prepare_interband_velocity(states.layout, local);
    for (auto& by_axis : velocity[0])
        for (auto& v : by_axis)
            for (int i = 0; i < 5; ++i) v(i, i) = 0.0;
    assert_velocity_equal(states.collect(local), velocity);
    velocity[0][2][1](4, 0) += 1.0e-3;
    local = states.distribute(velocity);
    assert(throws([&] { librpa_int::qsgw::prepare_interband_velocity(states.layout, local); }));
}

void test_rectangular_reference_frame_preserves_saved_rotation()
{
    for (const int spinors : {1, 2})
    {
        const int aos = 3;
        const int components = aos * spinors;
        MeanField reference(1, 1, 2, aos, spinors);
        // Full row rank without assuming orthonormal AO coordinates.
        Matz rows(2, components, librpa_int::MAJOR::COL);
        rows(0, 0) = 1.2;
        rows(0, 1) = cplxdb(0.2, 0.3);
        rows(1, 0) = cplxdb(-0.1, 0.4);
        rows(1, 1) = 0.9;
        rows(1, components - 1) = cplxdb(0.3, -0.2);
        for (int spinor = 0; spinor < spinors; ++spinor)
        {
            ComplexMatrix block(2, aos);
            for (int band = 0; band < 2; ++band)
                for (int ao = 0; ao < aos; ++ao)
                    block(band, ao) = rows(band, ao * spinors + spinor);
            reference.get_eigenvectors()[0][spinor][0] = block;
        }
        const MeanField before = reference;
        const auto initial = reference_basis_rotation(reference, reference);
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) assert_close(initial.at(0).at(0)(i, j), i == j ? 1.0 : 0.0);

        SpinKMatrixMap hamiltonian;
        Matz h(2, 2, librpa_int::MAJOR::COL);
        h(0, 0) = -0.5;
        h(1, 1) = 0.7;
        h(0, 1) = cplxdb(0.2, -0.3);
        h(1, 0) = std::conj(h(0, 1));
        hamiltonian[0][0] = h;
        MeanField live = reference;
        const auto diagonalization = diagonalize_in_reference_basis(live, reference, hamiltonian);
        const cplxdb phases[2] = {std::polar(1.0, 0.37), std::polar(1.0, -0.61)};
        for (int spinor = 0; spinor < spinors; ++spinor)
        {
            auto& block = live.get_eigenvectors()[0][spinor][0];
            for (int band = 0; band < 2; ++band)
                for (int ao = 0; ao < aos; ++ao) block(band, ao) *= phases[band];
        }
        const auto saved = live;
        const auto rotation = reference_basis_rotation(live, reference);
        const auto& u = rotation.at(0).at(0);
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                assert_close(u(i, j), diagonalization.at(0).at(0)(i, j) * phases[j]);
        const auto reconstructed = transpose(u, false) * rows;
        const auto actual = collect_wfc_rows(live);
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < components; ++j) assert_close(reconstructed(i, j), actual(i, j));
        const auto diagonal = transpose(u, true) * h * u;
        assert_close(diagonal(0, 1), 0.0);
        assert_close(diagonal(1, 0), 0.0);
        assert_close(diagonal(0, 0), live.get_eigenvals()[0](0, 0));
        assert_close(diagonal(1, 1), live.get_eigenvals()[0](0, 1));
        assert_meanfield_equal(reference, before);
        assert_meanfield_equal(live, saved);
    }
}

}  // namespace

int main(int argc, char** argv)
{
    return librpa_test::run_mpi_test(
        argc, argv,
        []
        {
            test_scoped_reference_eigenvectors_restores_live_state();
            test_fixed_reference_updates_live_wfc_from_mf0_each_iteration();
            test_rectangular_reference_frame_preserves_saved_rotation();
            test_velocity_basis_unitary_is_aligned_to_fixed_reference();
            test_distributed_diagonalization_and_velocity_rotation();
            test_interband_preparation();
        });
}
