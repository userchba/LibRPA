// Distributed AO Hamiltonian of a QSGW state and its velocity against the dense formulas.

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/qsgw/headwing_velocity.h"
#include "../math/lapack_connector.h"
#include "../utils/constants.h"
#include "dense_velocity.h"
#include "distributed_states.h"

using namespace librpa_int;
using librpa_test::complete_hermitian_upper;
using librpa_test::DistributedStates;
using librpa_test::fourier;
using librpa_test::LocalizedAoOperators;
using qsgw::AoHamiltonian;
using Cell = Vector3_Order<int>;

namespace
{

const Matrix3 lattice(3.0, 0.2, 0.0, -0.4, 4.0, 0.1, 0.3, 0.0, 5.0);

void require_small(const double error, const double tolerance, const std::string &label)
{
    if (!(error <= tolerance))
        throw std::runtime_error(label + " differs by " + std::to_string(error));
}

double difference(const Matz &a, const Matz &b)
{
    if (a.nr() != b.nr() || a.nc() != b.nc()) return INFINITY;
    double result = 0.0;
    for (int i = 0; i < a.nr(); ++i)
        for (int j = 0; j < a.nc(); ++j) result = std::max(result, std::abs(a(i, j) - b(i, j)));
    return result;
}

// A row-major copy with its own storage. The products need equal storage orders.
Matz rows(const Matz &matrix)
{
    Matz result = matrix.copy();
    result.swap_to_row_major();
    return result;
}

// Deterministic values with no symmetry between rows, columns and cells.
cplxdb value(const int seed, const int i, const int j)
{
    return {std::sin(1.3 * seed + 2.1 * i + 0.7 * j + 0.3), std::cos(0.9 * seed - 1.7 * i + 2.3 * j)};
}

void add_pair(LocalizedMatrix &blocks, const Cell &r, const int n, const double scale,
              const int seed)
{
    Matz block(n, n, MAJOR::ROW);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) block(i, j) = scale * value(seed, i, j);
    const Cell opposite(-r.x, -r.y, -r.z);
    for (const auto &[cell, matrix] :
         {std::pair<Cell, Matz>{r, block}, {opposite, transpose(block, true)}})
        if (blocks.count(cell))
            blocks.at(cell) += matrix;
        else
            blocks.emplace(cell, matrix.copy());
}

// Eigenstates of H(k) C = S(k) C E for the complete real-space model.
void solve(const LocalizedMatrix &hamiltonian, const LocalizedAoOperators &operators,
           const std::vector<Vector3_Order<double>> &kpoints, const int spin, MeanField &mf)
{
    const int n = operators.dimension, n_spinor = mf.get_n_spinor();
    for (int ik = 0; ik < static_cast<int>(kpoints.size()); ++ik)
    {
        Matz c = rows(fourier(hamiltonian, kpoints[ik], n, lattice));
        Matz s = complete_hermitian_upper(fourier(operators.overlap, kpoints[ik], n, lattice));
        c.swap_to_col_major();
        s.swap_to_col_major();
        std::vector<double> energies(n), rwork(3 * n);
        std::vector<cplxdb> work(4 * n);
        const int itype = 1;
        const char jobz = 'V', uplo = 'U';
        int info = 0, lwork = static_cast<int>(work.size());
        zhegv_(&itype, &jobz, &uplo, &n, c.ptr(), &n, s.ptr(), &n, energies.data(), work.data(),
               &lwork, rwork.data(), &info);
        if (info != 0) throw std::runtime_error("The test overlap is not positive definite");
        std::copy(energies.begin(), energies.end(), &mf.get_eigenvals()[spin](ik, 0));
        for (int spinor = 0; spinor < n_spinor; ++spinor)
        {
            auto &wfc = mf.get_eigenvectors()[spin][spinor][ik];
            wfc.create(n, n / n_spinor);
            for (int band = 0; band < n; ++band)
                for (int ao = 0; ao < wfc.nc; ++ao) wfc(band, ao) = c(ao * n_spinor + spinor, band);
        }
    }
}

Matz frame(const MeanField &mf, const int spin, const int ik)
{
    const int n = mf.get_n_states(), n_spinor = mf.get_n_spinor();
    Matz u(n, n, MAJOR::ROW);
    for (int spinor = 0; spinor < n_spinor; ++spinor)
        for (int band = 0; band < n; ++band)
            for (int ao = 0; ao < mf.get_n_aos(); ++ao)
                u(ao * n_spinor + spinor, band) = (*mf.find_wfc(spin, spinor, ik))(band, ao);
    return u;
}

SparseOperator share_out(const LocalizedMatrix &blocks)
{
    const auto &comm = global::mpi_comm_global_h;
    std::vector<LibrpaLocalizedEntry> entries;
    int count = 0;
    for (const auto &[r, block] : blocks)
    {
        // A zero entry on one rank declares the block.
        if (comm.is_root()) entries.push_back({0, 0, {r.x, r.y, r.z}, {0.0, 0.0}});
        for (int i = 0; i < block.nr(); ++i)
            for (int j = 0; j < block.nc(); ++j)
                if (count++ % comm.nprocs == comm.myid)
                    entries.push_back({i, j, {r.x, r.y, r.z},
                                       {block(i, j).real(), block(i, j).imag()}});
    }
    return SparseOperator({entries.size(), entries.data()}, comm);
}

NativeOperators share_out(const LocalizedAoOperators &dense,
                          const std::vector<LocalizedMatrix> &hamiltonian)
{
    NativeOperators result;
    result.dimension = dense.dimension;
    result.overlap = share_out(dense.overlap);
    for (int axis = 0; axis < 3; ++axis) result.position[axis] = share_out(dense.position[axis]);
    for (const auto &blocks : hamiltonian)
        result.hamiltonian.push_back(share_out(blocks));
    return result;
}

LocalizedMatrix collect(const DistributedStates &states, const AoHamiltonian &hamiltonian,
                        const int spin)
{
    LocalizedMatrix result;
    for (const auto &r : hamiltonian.support(spin))
        result.emplace(r, states.share(hamiltonian.block(spin, r)));
    return result;
}

PeriodicBoundaryData make_mesh(const Cell &period)
{
    PeriodicBoundaryData pbc;
    pbc.latvec = lattice;
    pbc.set_period(period.x, period.y, period.z);
    pbc.kfrac_list.clear();
    for (int x = 0; x < period.x; ++x)
        for (int y = 0; y < period.y; ++y)
            for (int z = 0; z < period.z; ++z)
                pbc.kfrac_list.emplace_back(double(x) / period.x, double(y) / period.y,
                                            double(z) / period.z);
    pbc.weight_k.assign(pbc.kfrac_list.size(), 1.0 / pbc.kfrac_list.size());
    return pbc;
}

// Dense H(R) = H_DFT(R) + w(R)/N_k sum_k e^{-ik.R} (D h D^dagger - H_DFT(k)).
LocalizedMatrix dense_reconstruction(const LocalizedMatrix &native,
                                     const LocalizedAoOperators &operators,
                                     const MeanField &reference, const std::map<int, Matz> &current,
                                     const int spin, const PeriodicBoundaryData &pbc)
{
    const int n = operators.dimension, nk = static_cast<int>(pbc.kfrac_list.size());
    LocalizedMatrix result;
    for (const auto &[r, block] : native) result.emplace(r, block.copy());
    const std::array<int, 3> period{pbc.period.x, pbc.period.y, pbc.period.z};
    std::vector<std::pair<Cell, double>> cells;
    for (int x = -period[0]; x <= period[0]; ++x)
        for (int y = -period[1]; y <= period[1]; ++y)
            for (int z = -period[2]; z <= period[2]; ++z)
            {
                double weight = 1.0;
                const std::array<int, 3> r{x, y, z};
                for (int a = 0; a < 3; ++a)
                    if (2 * std::abs(r[a]) > period[a])
                        weight = 0.0;
                    else if (2 * std::abs(r[a]) == period[a])
                        weight *= 0.5;
                if (weight > 0.0) cells.push_back({{x, y, z}, weight});
            }
    for (int ik = 0; ik < nk; ++ik)
    {
        const auto &k = pbc.kfrac_list[ik];
        const Matz s = complete_hermitian_upper(fourier(operators.overlap, k, n, lattice));
        const Matz u = frame(reference, spin, ik);
        // U is S-orthonormal here, so the dual frame is S U.
        const Matz dual = s * u;
        const Matz delta =
            dual * rows(current.at(ik)) * transpose(dual, true) - fourier(native, k, n, lattice);
        for (const auto &[r, weight] : cells)
        {
            const cplxdb factor = weight / nk * std::conj(localized_operator::phase(k, r));
            Matz term = delta.copy();
            for (std::size_t i = 0; i < term.size(); ++i) term.ptr()[i] *= factor;
            if (result.count(r))
                result.at(r) += term;
            else
                result.emplace(r, term);
        }
    }
    return result;
}

void test_against_dense(const int n_spins, const int n_spinor, const int n, const Cell &period)
{
    const auto pbc = make_mesh(period);
    const int nk = pbc.get_n_cells_bvk();
    LocalizedAoOperators operators;
    operators.dimension = n;
    // Spinor blocks of S are equal and have no spin-flip part, but the kernel
    // does not use this property.
    Matz onsite(n, n, MAJOR::ROW);
    for (int i = 0; i < n; ++i) onsite(i, i) = 1.0 + 0.05 * i;
    operators.overlap.emplace(Cell(0, 0, 0), onsite);
    add_pair(operators.overlap, {1, 0, 0}, n, 0.02 / n, 3);
    add_pair(operators.overlap, {0, 1, 0}, n, 0.02 / n, 4);
    for (int axis = 0; axis < 3; ++axis)
    {
        add_pair(operators.position[axis], {0, 0, 0}, n, 0.2, 5 + axis);
        add_pair(operators.position[axis], {1, 0, 0}, n, 0.05, 8 + axis);
    }
    MeanField reference(n_spins, nk, n, n / n_spinor, n_spinor);
    MeanField live = reference;
    std::vector<LocalizedMatrix> native(n_spins), current(n_spins);
    SpinKMatrixMap target;
    for (int spin = 0; spin < n_spins; ++spin)
    {
        Matz levels(n, n, MAJOR::ROW);
        for (int i = 0; i < n; ++i) levels(i, i) = -0.6 + 0.35 * i + 0.1 * spin;
        native[spin].emplace(Cell(0, 0, 0), levels);
        add_pair(native[spin], {1, 0, 0}, n, 0.03, 20 + spin);
        // This range aliases on every mesh of the test and must survive.
        add_pair(native[spin], {3, 1, 0}, n, 0.02, 30 + spin);
        solve(native[spin], operators, pbc.kfrac_list, spin, reference);
        for (const auto &[r, block] : native[spin]) current[spin].emplace(r, block.copy());
        add_pair(current[spin], {0, 0, 0}, n, 0.02, 40 + spin);
        for (int ik = 0; ik < nk; ++ik)
        {
            const Matz u = frame(reference, spin, ik);
            target[spin][ik] = transpose(u, true) *
                               fourier(current[spin], pbc.kfrac_list[ik], n, lattice) * u;
            target[spin][ik].swap_to_col_major();
        }
    }

    const DistributedStates states(reference);
    const MeanField local_reference = states.distribute(reference);
    const NativeOperators sparse = share_out(operators, native);
    AoHamiltonian hamiltonian(states.layout, local_reference, sparse, pbc);
    hamiltonian.set(states.distribute(target));
    std::vector<LocalizedMatrix> dense;
    double interpolation = 0.0;
    for (int spin = 0; spin < n_spins; ++spin)
    {
        dense.push_back(dense_reconstruction(native[spin], operators, reference, target[spin], spin,
                                             pbc));
        const auto actual = collect(states, hamiltonian, spin);
        if (actual.size() != dense[spin].size())
            throw std::runtime_error("The support of H(R) differs from the dense formula");
        for (const auto &[r, block] : actual)
            require_small(difference(block, dense[spin].at(r)), 1e-13, "H(R)");
        solve(actual, operators, pbc.kfrac_list, spin, live);
        // An on-site correction does not alias, so H(k) is exact off the mesh too.
        const Vector3_Order<double> probe(0.13, 0.21, -0.37);
        interpolation = std::max(interpolation, difference(fourier(actual, probe, n, lattice),
                                                           fourier(current[spin], probe, n, lattice)));
    }
    require_small(interpolation, 1e-12, "H(k) between the mesh points");

    const auto result = hamiltonian.velocity(states.distribute(live), true);
    const auto velocity = states.collect(result.velocity);
    for (int spin = 0; spin < n_spins; ++spin)
        for (int ik = 0; ik < nk; ++ik)
        {
            const double *energies = &live.get_eigenvals()[spin](ik, 0);
            const auto expected = librpa_test::dense_velocity(
                dense[spin], operators, pbc.kfrac_list[ik], lattice,
                std::vector<double>(energies, energies + n), frame(live, spin, ik));
            for (int axis = 0; axis < 3; ++axis)
                for (int upper = 0; upper < n; ++upper)
                    for (int lower = 0; lower <= upper; ++lower)
                    {
                        cplxdb v = velocity[spin][ik][axis](upper, lower);
                        if (upper == lower) v = v.real();
                        require_small(
                            std::abs(v - expected[axis](upper, lower)), 1e-11,
                            "velocity");
                    }
        }
    // The new state replaces the old correction.
    SpinKMatrixMap unchanged;
    for (int spin = 0; spin < n_spins; ++spin)
        for (int ik = 0; ik < nk; ++ik)
        {
            unchanged[spin][ik] = Matz(n, n, MAJOR::COL);
            for (int i = 0; i < n; ++i)
                unchanged[spin][ik](i, i) = reference.get_eigenvals()[spin](ik, i);
        }
    hamiltonian.set(states.distribute(unchanged));
    for (const auto &[r, block] : collect(states, hamiltonian, 0))
        require_small(difference(block, native[0].count(r) ? native[0].at(r)
                                                           : Matz(n, n, MAJOR::ROW)),
                      1e-12, "H(R) of the DFT state");
}

void test_finite_reference_metric()
{
    const auto pbc = make_mesh({1, 1, 1});
    const Cell origin(0, 0, 0);
    MeanField reference(1, 1, 2, 2);
    auto &wfc = reference.get_eigenvectors()[0][0][0];
    wfc.create(2, 2);
    wfc.zero_out();
    wfc(0, 0) = 1.0 + 1e-7;
    wfc(1, 1) = (1.0 - 1e-7) / std::sqrt(1e-3);
    LocalizedAoOperators operators;
    operators.dimension = 2;
    operators.overlap.emplace(
        origin, Matz({{{1.0, 0.0}, {0.0, 0.0}}, {{0.0, 0.0}, {1e-3, 0.0}}}, MAJOR::ROW));
    // DFT energies -0.5 and 20 Ha in this frame.
    reference.get_eigenvals()[0](0, 0) = -0.5;
    reference.get_eigenvals()[0](0, 1) = 20.0;
    const std::vector<LocalizedMatrix> native{
        {{origin, Matz({{{-0.5, 0.0}, {0.0, 0.0}}, {{0.0, 0.0}, {20.0e-3, 0.0}}}, MAJOR::ROW)}}};
    Matz h({{{-0.5, 0.0}, {0.012, 0.008}}, {{0.012, -0.008}, {20.0, 0.0}}}, MAJOR::COL);
    const Matz u = frame(reference, 0, 0);

    // The energies of the scaled states would exceed the frame gate at 20 Ha.
    for (int band = 0; band < 2; ++band)
        reference.get_eigenvals()[0](0, band) *= std::norm(wfc(band, band)) *
                                                 operators.overlap.at(origin)(band, band).real();
    const DistributedStates states(reference);
    const MeanField local_reference = states.distribute(reference);
    const NativeOperators sparse = share_out(operators, native);
    AoHamiltonian hamiltonian(states.layout, local_reference, sparse, pbc);
    hamiltonian.set(states.distribute(SpinKMatrixMap{{0, {{0, h}}}}));
    if (!(hamiltonian.reference_metric > 1e-7 && hamiltonian.reference_metric < 1e-6))
        throw std::runtime_error("The reference metric residual is not the model value");
    const Matz projected =
        transpose(u, true) * rows(states.share(hamiltonian.block(0, origin))) * u;
    require_small(difference(projected, h), 1e-12, "projected Hamiltonian");
    // S U h U^dagger S amplifies this accepted metric defect beyond the 1e-4 eV
    // frame gate, mostly in the high-energy band.
    const Matz su = operators.overlap.at(origin) * u;
    const Matz direct = transpose(u, true) * su * rows(h) * transpose(su, true) * u;
    if (!(std::abs(direct(1, 1) - h(1, 1)) > 1e-4 / HA2EV))
        throw std::runtime_error("The test does not separate the two embeddings");
}

void test_native_hermiticity()
{
    const auto pbc = make_mesh({1, 1, 1});
    MeanField reference(1, 1, 2, 2);
    LocalizedAoOperators operators;
    operators.dimension = 2;
    Matz unit(2, 2, MAJOR::ROW), levels(2, 2, MAJOR::ROW);
    unit(0, 0) = unit(1, 1) = 1.0;
    levels(1, 1) = 1.0;
    operators.overlap.emplace(Cell(0, 0, 0), unit);
    LocalizedMatrix native{{Cell(0, 0, 0), levels}};
    solve(native, operators, pbc.kfrac_list, 0, reference);
    const DistributedStates states(reference);
    const MeanField local_reference = states.distribute(reference);
    add_pair(native, {2, 0, 0}, 2, 0.01, 1);
    for (const double defect : {0.0, 1e-8})
    {
        native.at(Cell(2, 0, 0))(0, 1) += defect;
        const NativeOperators sparse = share_out(operators, {native});
        bool rejected = false;
        try
        {
            const AoHamiltonian hamiltonian(states.layout, local_reference, sparse, pbc);
        }
        catch (const std::exception &error)
        {
            rejected = std::string(error.what()).find("H(-R)") != std::string::npos;
        }
        if (rejected != (defect != 0.0))
            throw std::runtime_error("The Hermiticity gate of H(R) is wrong");
    }
}

}  // namespace

int main(int argc, char **argv)
{
    return librpa_test::run_mpi_test(argc, argv,
                                     []
                                     {
                                         test_against_dense(2, 1, 5, {4, 1, 1});
                                         test_against_dense(1, 2, 6, {2, 3, 1});
                                         test_against_dense(1, 1, 3, {1, 1, 1});
                                         test_finite_reference_metric();
                                         test_native_hermiticity();
                                         if (global::mpi_comm_global_h.is_root())
                                             std::cout << "QSGW head/wing velocity tests passed"
                                                       << std::endl;
                                     });
}
