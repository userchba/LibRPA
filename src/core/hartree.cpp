#include "hartree.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <stdexcept>

#include "../math/la_connector.h"
#include "../math/lapack_connector.h"
#include "../mpi/collective_stage.h"
#include "bloch_operator.h"

namespace librpa_int
{
namespace
{
constexpr double two_pi = 6.283185307179586476925286766559;

bool all_finite(const double* values, const std::size_t size)
{
    return std::all_of(values, values + size, [](const double v) { return std::isfinite(v); });
}

void check_mesh(const PeriodicBoundaryData& pbc, const int n_kpoints)
{
    const auto& period = pbc.period_array;
    if (*std::min_element(period.begin(), period.end()) <= 0 || n_kpoints <= 0 ||
        static_cast<int>(pbc.kfrac_list.size()) != n_kpoints ||
        pbc.get_n_cells_bvk() != n_kpoints)
        throw std::invalid_argument("Hartree requires the complete regular full-BZ mesh");
    std::set<std::array<int, 3>> residues;
    for (const auto& k : pbc.kfrac_list)
    {
        const auto& k0 = pbc.kfrac_list[0];
        const std::array<double, 3> difference{k.x - k0.x, k.y - k0.y, k.z - k0.z};
        std::array<int, 3> residue{};
        for (int axis = 0; axis != 3; ++axis)
        {
            const double index = difference[axis] * period[axis];
            if (!(std::abs(index - std::round(index)) <= 1e-8))
                throw std::invalid_argument("Hartree k points do not form a regular BvK mesh");
            const int rounded = static_cast<int>(std::round(index));
            residue[axis] = (rounded % period[axis] + period[axis]) % period[axis];
        }
        if (!residues.insert(residue).second)
            throw std::invalid_argument(
                "Hartree full-BZ mesh contains equivalent duplicate k points");
    }
}

//! One RI block and its AO pairs in the list of real-space entries.
struct PairBlock
{
    const RI::Tensor<double>* coefficients;
    int aux_begin, n_aux, n_pairs;
    //! exp(2 pi i k0.(R - image)) / n_images for each image of R.
    std::vector<cplxdb> weights;
    //! The entries [image][AO_I][AO_J] start here.
    std::size_t first_entry;
};
}  // namespace

void check_hartree_input(const HartreeInput& input, const AtomicBasis& basis_wfc,
                         const AtomicBasis& basis_aux, const MpiCommHandler& comm)
{
    const int n_atoms = static_cast<int>(basis_wfc.n_atoms);
    const auto is_atom = [&](const int atom) { return atom >= 0 && atom < n_atoms; };
    std::vector<int> owners;
    collective_all_stage(
        comm, "Hartree input",
        [&]
        {
            if (n_atoms <= 0 || basis_aux.n_atoms != basis_wfc.n_atoms)
                throw std::invalid_argument("Hartree requires matching AO and auxiliary bases");
            owners.assign(static_cast<std::size_t>(n_atoms) * n_atoms, 0);
            for (const auto& [pair, v] : input.coulomb_q0)
            {
                const auto [i, j] = pair;
                if (!is_atom(i) || !is_atom(j) || i > j ||
                    v.nr != static_cast<int>(basis_aux.get_atom_nb(i)) ||
                    v.nc != static_cast<int>(basis_aux.get_atom_nb(j)))
                    throw std::invalid_argument(
                        "Hartree q=0 metric does not match the selected auxiliary basis");
                if (!all_finite(v.c, v.size))
                    throw std::invalid_argument("Hartree q=0 metric contains nonfinite data");
                if (i == j)
                    for (int row = 0; row != v.nr; ++row)
                        for (int column = 0; column != row; ++column)
                            if (std::abs(v(row, column) - v(column, row)) >
                                1e-10 * std::max(1.0, std::abs(v(row, column))))
                                throw std::invalid_argument("Hartree q=0 metric is not symmetric");
                owners[static_cast<std::size_t>(i) * n_atoms + j] = 1;
            }
            for (const auto& [i, by_jr] : input.cs.data_libri)
                for (const auto& [jr, c] : by_jr)
                {
                    const int j = jr.first;
                    if (!is_atom(i) || !is_atom(j) || c.shape.size() != 3 || !c.data ||
                        c.shape[0] != basis_aux.get_atom_nb(i) ||
                        c.shape[1] != basis_wfc.get_atom_nb(i) ||
                        c.shape[2] != basis_wfc.get_atom_nb(j) ||
                        c.data->size() != c.shape[0] * c.shape[1] * c.shape[2])
                        throw std::invalid_argument(
                            "Hartree RI coefficients do not match the AO and auxiliary bases");
                    if (!all_finite(c.ptr(), c.data->size()))
                        throw std::invalid_argument(
                            "Hartree RI coefficients contain nonfinite data");
                }
        });
    comm.allreduce(MPI_IN_PLACE, owners.data(), static_cast<int>(owners.size()), MPI_SUM);
    const int most = *std::max_element(owners.begin(), owners.end());
    if (most == 0)
        throw std::invalid_argument(
            "Hartree requires a bare q=0 Coulomb metric with an explicit zero mode");
    if (most > 1)
        throw std::invalid_argument("Hartree q=0 metric blocks must have unique MPI ownership");
    const auto blocks = gather_hartree_blocks(input, comm);
    collective_root_stage(
        comm, "Hartree RI coefficients",
        [&]
        {
            if (blocks.empty())
                throw std::invalid_argument("Hartree requires localized RI coefficients");
            const auto repeated = [](const auto& a, const auto& b)
            { return std::equal(a.begin(), a.end() - 1, b.begin()); };
            if (std::adjacent_find(blocks.begin(), blocks.end(), repeated) != blocks.end())
                throw std::invalid_argument("Hartree RI blocks must have unique MPI ownership");
        });
}

std::vector<std::array<int, 6>> gather_hartree_blocks(const HartreeInput& input,
                                                      const MpiCommHandler& comm)
{
    std::vector<std::array<int, 6>> local;
    for (const auto& [i, by_jr] : input.cs.data_libri)
        for (const auto& [jr, c] : by_jr)
            local.push_back({i, jr.first, jr.second[0], jr.second[1], jr.second[2], comm.myid});
    const int count = static_cast<int>(6 * local.size());
    std::vector<int> counts(comm.nprocs), begin(comm.nprocs + 1, 0);
    MPI_Gather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm.comm);
    std::partial_sum(counts.begin(), counts.end(), begin.begin() + 1);
    std::vector<std::array<int, 6>> all(begin.back() / 6);
    MPI_Gatherv(local.data(), count, MPI_INT, all.data(), counts.data(), begin.data(), MPI_INT, 0,
                comm.comm);
    std::sort(all.begin(), all.end());
    return all;
}

std::map<int, Matz> hartree_density(const StateLayout& layout, const MeanField& mf)
{
    int n_occupied = 0;
    collective_all_stage(
        layout.comm(), "Hartree density",
        [&]
        {
            layout.check(mf, "Hartree");
            for (const auto& weight : mf.get_weight())
                for (int k = 0; k != weight.nr; ++k)
                    for (int band = 0; band != weight.nc; ++band)
                    {
                        if (!std::isfinite(weight(k, band)) || weight(k, band) < 0.0)
                            throw std::invalid_argument(
                                "Hartree occupations must be finite and nonnegative");
                        if (weight(k, band) > 0.0) n_occupied = std::max(n_occupied, band + 1);
                    }
        });
    const auto& wfc = layout.wfc;
    const ArrayDesc ao = layout.aos();
    const int nao = wfc.m();
    const cplxdb unused{};
    std::map<int, Matz> result;
    for (const int k : layout.grid.kpoints_local())
    {
        Matz density(ao.m_loc(), ao.n_loc(), MAJOR::COL);
        for (int spin = 0; spin != mf.get_n_spins(); ++spin)
            for (int spinor = 0; spinor != mf.get_n_spinor(); ++spinor)
            {
                // A row-major [band, AO] block has the storage of a column-major AO x band one.
                const ComplexMatrix& states = *mf.find_wfc(spin, spinor, k);
                Matz weighted(wfc.m_loc(), wfc.n_loc(), MAJOR::COL);
                for (int band = 0; band != states.nr; ++band)
                {
                    const double weight = mf.get_weight()[spin](k, wfc.indx_l2g_c(band));
                    for (int i = 0; i != states.nc; ++i)
                        weighted(i, band) = weight * states(band, i);
                }
                LaConnector::pgemm_host<cplxdb>(
                    'N', 'C', nao, nao, n_occupied, 1.0, weighted.ptr(), wfc,
                    states.c != nullptr ? states.c : &unused, wfc, 1.0, density.ptr(), ao);
            }
        result.emplace(k, std::move(density));
    }
    return result;
}

std::vector<std::map<int, Matz>> compute_hartree_ao(
    const AtomicBasis& basis_wfc, const AtomicBasis& basis_aux, const HartreeInput& input,
    const PeriodicBoundaryData& pbc, const StateLayout& layout,
    const std::map<int, Matz>& density, const AtomPairBvKRemap<atom_t>& bvk_remap,
    const std::vector<HartreeTarget>& targets)
{
    const auto& comm = layout.comm();
    std::vector<PairBlock> blocks;
    std::vector<LibrpaLocalizedEntry> entries;
    collective_all_stage(
        comm, "Hartree operator",
        [&]
        {
            check_mesh(pbc, layout.n_kpoints());
            const auto& k0 = pbc.kfrac_list[0];
            for (const auto& [i, by_jr] : input.cs.data_libri)
                for (const auto& [jr, c] : by_jr)
                {
                    const auto& [j, cell] = jr;
                    const Vector3_Order<int> r(cell[0], cell[1], cell[2]);
                    const Vector3_Order<int> folded = r % pbc.period;
                    const auto* remapped = bvk_remap.find_R_bvk({i, j}, folded);
                    const std::vector<Vector3_Order<int>> images =
                        remapped != nullptr && !remapped->empty()
                            ? *remapped
                            : std::vector<Vector3_Order<int>>{folded};
                    const int n_i = static_cast<int>(c.shape[1]);
                    const int n_j = static_cast<int>(c.shape[2]);
                    PairBlock block{&c,
                                    static_cast<int>(basis_aux.get_global_index(i, 0)),
                                    static_cast<int>(c.shape[0]),
                                    n_i * n_j,
                                    {},
                                    entries.size()};
                    const int row = static_cast<int>(basis_wfc.get_global_index(i, 0));
                    const int column = static_cast<int>(basis_wfc.get_global_index(j, 0));
                    for (const auto& image : images)
                    {
                        block.weights.push_back(std::polar(
                            1.0 / images.size(),
                            two_pi * (k0.x * (r.x - image.x) + k0.y * (r.y - image.y) +
                                      k0.z * (r.z - image.z))));
                        for (int a = 0; a != n_i; ++a)
                            for (int b = 0; b != n_j; ++b)
                                entries.push_back(
                                    {row + a, column + b, {image.x, image.y, image.z}, {0.0, 0.0}});
                    }
                    blocks.push_back(std::move(block));
                }
        });

    // D_ij(R) = sum_k e^{-ik.R} D_ij(k) at the AO pairs of the local RI blocks.
    std::vector<cplxdb> density_r;
    {
        const KPointGrids grids(comm, layout.world, &layout.grid, layout.n_kpoints());
        const ArrayDesc ao = layout.aos();
        density_r = BlochOperator(comm, grids, ao, {entries.size(), entries.data()},
                                  Completion::None, 1)
                        .at_entries(density, pbc.kfrac_list);
    }

    // Q_mu = sum_k Tr[(C_mu(k) + C_mu(k)^dagger) D(k)] and Phi = V(q=0) Q.
    const int n_aux = static_cast<int>(basis_aux.nb_total);
    std::vector<double> charge(n_aux, 0.0), potential(n_aux, 0.0), pairs;
    for (const auto& block : blocks)
    {
        pairs.assign(block.n_pairs, 0.0);
        const cplxdb* d = density_r.data() + block.first_entry;
        for (const cplxdb& weight : block.weights)
            for (double& pair : pairs) pair += (weight * std::conj(*d++)).real();
        LapackConnector::gemv('N', block.n_aux, block.n_pairs, 2.0, block.coefficients->ptr(),
                              block.n_pairs, pairs.data(), 1, 1.0, charge.data() + block.aux_begin,
                              1);
    }
    comm.allreduce(MPI_IN_PLACE, charge.data(), n_aux, MPI_SUM);
    for (const auto& [pair, v] : input.coulomb_q0)
    {
        const auto i = basis_aux.get_global_index(pair.first, 0);
        const auto j = basis_aux.get_global_index(pair.second, 0);
        LapackConnector::gemv('N', v.nr, v.nc, 1.0, v.c, v.nc, charge.data() + j, 1, 1.0,
                              potential.data() + i, 1);
        if (i != j)
            LapackConnector::gemv('T', v.nr, v.nc, 1.0, v.c, v.nc, charge.data() + i, 1, 1.0,
                                  potential.data() + j, 1);
    }
    comm.allreduce(MPI_IN_PLACE, potential.data(), n_aux, MPI_SUM);

    // H(k) = A(k) + A(k)^dagger with A_ij(R) = sum_mu C_mu,ij(R) Phi_mu.
    for (const auto& block : blocks)
    {
        pairs.assign(block.n_pairs, 0.0);
        LapackConnector::gemv('T', block.n_aux, block.n_pairs, 1.0, block.coefficients->ptr(),
                              block.n_pairs, potential.data() + block.aux_begin, 1, 0.0,
                              pairs.data(), 1);
        auto* entry = entries.data() + block.first_entry;
        for (const cplxdb& weight : block.weights)
            for (const double value : pairs)
            {
                entry->value_ri[0] = weight.real() * value;
                entry->value_ri[1] = weight.imag() * value;
                ++entry;
            }
    }
    std::vector<std::map<int, Matz>> result;
    for (const auto& target : targets)
    {
        const auto& groups = target.layout.grid;
        const KPointGrids grids(comm, target.layout.world, &groups, target.layout.n_kpoints());
        const ArrayDesc ao = target.layout.aos();
        const BlochOperator hartree(comm, grids, ao, {entries.size(), entries.data()},
                                    Completion::AddAdjoint, 1);
        auto& matrices = result.emplace_back();
        for (int i = 0; i != grids.n_rounds(); ++i)
        {
            const auto round = grids.round(i);
            Matz h = hartree.sum(round, target.kpoints, pbc.latvec);
            if (round[grids.group] >= 0) matrices.emplace(round[grids.group], std::move(h));
        }
    }
    collective_all_stage(comm, "Hartree result",
                         [&]
                         {
                             for (const auto& matrices : result)
                                 for (const auto& [k, h] : matrices)
                                     if (!all_finite(reinterpret_cast<const double*>(h.ptr()),
                                                     2 * h.size()))
                                         throw std::runtime_error(
                                             "Hartree AO operator contains nonfinite data");
                         });
    return result;
}

}  // namespace librpa_int
