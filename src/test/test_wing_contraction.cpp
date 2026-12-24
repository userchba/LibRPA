// The distributed wing against the explicit sum over band pairs and AO pairs.
#include "../core/dielecmodel.h"

#include <mpi.h>

#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>

#include "../io/global_io.h"
#include "../mpi/global_mpi.h"
#include "../utils/constants.h"
#include "test_backend.h"

using namespace librpa_int;

namespace
{
using Z = std::complex<double>;

struct System
{
    std::string name;
    std::vector<std::size_t> orbitals, auxiliary;
    int n_states, n_kpoints, n_spins, n_spinor;
    bool partial_occupations, excluded_pairs;

    int n_basis() const
    {
        return static_cast<int>(std::accumulate(orbitals.begin(), orbitals.end(), std::size_t{0}));
    }
    int n_filled() const { return n_states / 3; }
    double occupation(int spin, int ik, int band) const
    {
        if (partial_occupations && band == n_filled()) return 0.37 + 0.05 * spin - 0.03 * ik;
        return band < n_filled() ? 1.0 : 0.0;
    }
    double energy(int spin, int ik, int band) const
    {
        return 0.043 * band + 0.02 * std::sin(1.3 * band + ik + 2 * spin);
    }
    double selection(int band) const { return band % 3 == 1 ? 0.6 : 0.0; }
    // Reproducible in every caller: a large argument would show the rounding of its products.
    static Z phase(int index) { return std::polar(1.0, TWO_PI * (index % 997) / 997.0); }
    // The wave functions and the velocity need not be orthonormal or Hermitian here.
    static Z wave_function(int spin, int spinor, int ik, int band, int ao)
    {
        return phase(7 * ao + 11 * band * (ao + 1) + 131 * ik + 53 * spinor + 211 * spin) +
               0.5 * phase(3 * ao * (band + 2) + 61 * ik + 17 * spinor);
    }
    static Z velocity(int spin, int ik, int axis, int upper, int lower)
    {
        return phase(5 * upper + 83 * lower + 101 * axis + 29 * ik) +
               0.3 * phase(2 * upper * (lower + 1) + 199 * axis + 41 * spin);
    }
    // Block of atoms I and J in the cell R along the first axis; one block is absent.
    static bool has_block(int I, int J, int R) { return !(I == 1 && J == 0) && std::abs(R) <= J; }
    static double coefficient(int I, int J, int R, int mu, int i, int j)
    {
        return std::sin(0.21 * i + 0.13 * j * (mu + 1) + I - 0.4 * J + 0.8 * R);
    }
};

std::vector<Matz> explicit_wing(const System &system, const std::vector<double> &frequencies,
                                const double prefactor)
{
    const AtomicBasis basis(system.orbitals), auxiliary(system.auxiliary);
    const int nao = system.n_basis(), n = system.n_states;
    const int n_abf = static_cast<int>(auxiliary.nb_total);
    std::vector<Matz> wing;
    for (std::size_t f = 0; f != frequencies.size(); ++f)
    {
        wing.emplace_back(n_abf, 3, MAJOR::COL);
        wing.back().zero_out();
    }
    for (int mu = 0; mu != n_abf; ++mu)
        for (int ik = 0; ik != system.n_kpoints; ++ik)
        {
            const int I = auxiliary.get_i_atom(mu), mu_I = auxiliary.get_local_index(mu, I);
            const int n_I = static_cast<int>(system.orbitals[I]);
            ComplexMatrix C(n_I, nao);
            for (int q = 0; q != nao; ++q)
            {
                const int J = basis.get_i_atom(q), j = basis.get_local_index(q, J);
                for (int R = -3; R <= 3; ++R)
                    if (System::has_block(I, J, R))
                        for (int i = 0; i != n_I; ++i)
                            C(i, q) += System::coefficient(I, J, R, mu_I, i, j) *
                                       std::polar(1.0, TWO_PI * ik * R / system.n_kpoints);
            }
            for (int spin = 0; spin != system.n_spins; ++spin)
            {
                ComplexMatrix c(n, n);
                for (int spinor = 0; spinor != system.n_spinor; ++spinor)
                {
                    ComplexMatrix u(nao, n), u_I(n_I, n);
                    for (int band = 0; band != n; ++band)
                    {
                        for (int ao = 0; ao != nao; ++ao)
                            u(ao, band) = system.wave_function(spin, spinor, ik, band, ao);
                        for (int i = 0; i != n_I; ++i)
                            u_I(i, band) = u(basis.get_global_index(I, i), band);
                    }
                    const auto one_sided = transpose(u_I, true) * (C * u);
                    c += one_sided + transpose(one_sided, true);
                }
                for (int i = 0; i != n; ++i)
                    for (int j = i + 1; j != n; ++j)
                    {
                        const double f_i = system.occupation(spin, ik, i);
                        const double f_j = system.occupation(spin, ik, j);
                        const double gap = system.energy(spin, ik, j) - system.energy(spin, ik, i);
                        const double retained =
                            system.excluded_pairs ? 1.0 - system.selection(i) * system.selection(j)
                                                  : 1.0;
                        for (int axis = 0; axis != 3; ++axis)
                        {
                            const Z cv = c(i, j) * System::velocity(spin, ik, axis, j, i);
                            const Z sum = (f_i * (1.0 - f_j) * std::conj(cv) +
                                           f_j * (1.0 - f_i) * cv) *
                                          retained * prefactor /
                                          static_cast<double>(system.n_kpoints);
                            for (std::size_t f = 0; f != frequencies.size(); ++f)
                                wing[f](mu, axis) +=
                                    sum / (gap * gap + frequencies[f] * frequencies[f]);
                        }
                    }
            }
        }
    return wing;
}

// n_groups k groups with distributed states, or the world grid with whole states for zero.
void check(const System &system, const BlacsCtxtHandler &world, const int n_groups)
{
    const auto &comm = global::mpi_comm_global_h;
    const int nao = system.n_basis(), n = system.n_states, nk = system.n_kpoints;
    const AtomicBasis basis(system.orbitals), auxiliary(system.auxiliary);
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    std::vector<double> kpoints;
    for (int ik = 0; ik != nk; ++ik) kpoints.insert(kpoints.end(), {TWO_PI * ik / nk, 0.0, 0.0});
    pbc.set_kgrids_kvec(nk, 1, 1, kpoints);

    Cs_LRI cs;
    cs.use_libri = true;
    // Each rank supplies other blocks than it needs.
    int block_id = 0;
    for (int I = 0; I != static_cast<int>(system.orbitals.size()); ++I)
        for (int J = 0; J != static_cast<int>(system.orbitals.size()); ++J)
            for (int R = -3; R <= 3; ++R)
            {
                if (!System::has_block(I, J, R) || block_id++ % comm.nprocs != comm.myid) continue;
                RI::Tensor<double> tensor(
                    {system.auxiliary[I], system.orbitals[I], system.orbitals[J]});
                for (std::size_t mu = 0; mu != system.auxiliary[I]; ++mu)
                    for (std::size_t i = 0; i != system.orbitals[I]; ++i)
                        for (std::size_t j = 0; j != system.orbitals[J]; ++j)
                            tensor(mu, i, j) = System::coefficient(I, J, R, mu, i, j);
                cs.data_libri[I][{J, {R, 0, 0}}] = tensor;
            }

    const bool grouped = n_groups != 0;
    KPointBlacsParallelContext groups;
    ArrayDesc desc_wfc;
    if (grouped)
    {
        groups.init(KPointBlacsProcessShape(n_groups, comm.nprocs / n_groups, true), comm.comm, nk);
        // Not the blocks of the contraction.
        desc_wfc = groups.create_array_desc(nao, n, 3, 2);
    }
    MeanField mf(system.n_spins, nk, n, nao, system.n_spinor);
    for (int spin = 0; spin != system.n_spins; ++spin)
        for (int ik = 0; ik != nk; ++ik)
        {
            for (int band = 0; band != n; ++band)
            {
                mf.get_eigenvals()[spin](ik, band) = system.energy(spin, ik, band);
                mf.get_weight()[spin](ik, band) = system.occupation(spin, ik, band) *
                                                  (system.n_spinor == 2 ? 1.0 : 2.0 / system.n_spins) /
                                                  nk;
            }
            for (int spinor = 0; spinor != system.n_spinor; ++spinor)
            {
                // Without k groups, one rank holds each whole component.
                if (grouped ? !groups.owns_kpoint(ik) : comm.myid != (ik + spinor) % comm.nprocs)
                    continue;
                auto &wfc = mf.get_eigenvectors()[spin][spinor][ik];
                wfc.create(grouped ? desc_wfc.n_loc() : n, grouped ? desc_wfc.m_loc() : nao);
                for (int band = 0; band != wfc.nr; ++band)
                    for (int ao = 0; ao != wfc.nc; ++ao)
                        wfc(band, ao) = system.wave_function(
                            spin, spinor, ik, grouped ? desc_wfc.indx_l2g_c(band) : band,
                            grouped ? desc_wfc.indx_l2g_r(ao) : ao);
            }
        }
    auto velocity = make_headwing_velocity(mf, world, grouped ? &groups : nullptr);
    velocity.fill(System::velocity);

    const std::vector<double> frequencies{0.0, 0.41, 1.26};
    diele_func df(mf, {}, pbc.kfrac_list, basis, auxiliary, frequencies, nao, n, system.n_spins,
                  static_cast<int>(auxiliary.nb_total), pbc, comm, world, grouped,
                  grouped ? &groups : nullptr, grouped ? &desc_wfc : nullptr);
    df.set_distributed_velocity(velocity);
    df.use_soc = system.n_spinor == 2;
    if (system.excluded_pairs)
    {
        std::vector<double> mask(n);
        for (int band = 0; band != n; ++band) mask[band] = system.selection(band);
        df.set_excluded_band_pairs(HeadwingBandSelection(
            system.n_spins, std::vector<std::vector<double>>(nk, mask)));
    }
    df.init(0.0, {});
    df.cal_wing(cs, 0.0, {});

    const auto expected = explicit_wing(
        system, frequencies,
        -df.cal_factor("wing") * headwing_spin_prefactor(system.n_spins, df.use_soc));
    double error = 0.0, magnitude = 0.0;
    for (std::size_t f = 0; f != frequencies.size(); ++f)
        for (int mu = 0; mu != expected[f].nr(); ++mu)
            for (int axis = 0; axis != 3; ++axis)
            {
                error = std::max(error, std::abs(df.get_wing_auxiliary()[f](mu, axis) -
                                                 expected[f](mu, axis)));
                magnitude = std::max(magnitude, std::abs(expected[f](mu, axis)));
            }
    error /= magnitude;
    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, comm.comm);
    if (comm.is_root())
        std::cout << system.name << ", " << n_groups << " k groups: relative error " << error
                  << std::endl;
    if (!(magnitude > 0.0 && error < 1.0e-12))
        throw std::runtime_error("The distributed wing differs from the explicit sum");
#ifdef LIBRPA_USE_DDLA
    // One group with all ranks uses the handle of the world grid.
    if (n_groups == 1 && (groups.blacs_h.ddla_handle || groups.blacs_h.ddla_cpu_handle))
        throw std::runtime_error("The k group created a second DDLA handle");
#endif
}

void check_all(const BlacsCtxtHandler &world)
{
    const std::vector<System> systems{
        {"closed shell at Gamma", {2, 5, 4}, {4, 3, 6}, 9, 1, 1, 1, false, false},
        {"partial occupations", {2, 5, 4}, {2, 1, 3}, 11, 3, 1, 1, true, false},
        {"two spins", {2, 5, 4}, {2, 1, 3}, 11, 2, 2, 1, true, false},
        {"spinors", {2, 5, 4}, {2, 1, 3}, 22, 3, 1, 2, true, false},
        // More than one block of the largest size in each index.
        {"many blocks", {90, 71}, {1, 2}, 150, 1, 1, 1, true, false},
    };
    const int n_ranks = global::mpi_comm_global_h.nprocs;
    for (const auto &system : systems)
    {
        check(system, world, 0);
        check(system, world, 1);
        if (system.n_kpoints > 1 && n_ranks % 2 == 0) check(system, world, 2);
    }
    check({"excluded pairs", {2, 5, 4}, {2, 1, 3}, 11, 3, 1, 1, true, true}, world, 0);
}
}  // namespace

int main(int argc, char **argv)
{
    int level;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &level);
    try
    {
        global::init_global_mpi(MPI_COMM_WORLD);
        global::init_global_io(false, "stdout", false);
        BlacsCtxtHandler world(MPI_COMM_WORLD);
        world.init();
        world.set_square_grid();
        librpa_test::read_test_backend(argc, argv);
        librpa_test::init_test_backend(world);
        check_all(world);
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    global::finalize_global_io();
    global::finalize_global_mpi();
    MPI_Finalize();
}
