#include "native_velocity.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <tuple>
#include <type_traits>
#include <vector>

#include "../io/global_io.h"
#include "../math/localized_operator.h"
#include "../math/scalapack_connector.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../mpi/collective_stage.h"
#include "../utils/constants.h"
#include "../utils/error.h"
#include "meanfield_mpi.h"

namespace
{
using namespace librpa_int;

// How the raw entries of an operator define its complete matrix. S and r use
// their upper triangle, as in compute_localized_velocity_in_frame.
enum class Completion
{
    None,       // H: all entries
    Hermitian,  // S: conjugate lower triangle and real diagonal
    Position,   // r: conjugate for row >= column; the caller subtracts i dS there
};

// The conjugate of M_ij(R) e^{ik.R} is a term of element (j,i) at -R. Adding it
// as an entry completes a matrix without a distributed transpose.
template <typename Emit>
void complete_entry(const LibrpaLocalizedEntry &entry, const Completion completion,
                    const Emit &emit)
{
    if (completion == Completion::None)
    {
        emit(entry);
        return;
    }
    if (entry.column < entry.row) return;
    const bool diagonal = entry.row == entry.column;
    const double scale = diagonal && completion == Completion::Hermitian ? 0.5 : 1.0;
    LibrpaLocalizedEntry term = entry;
    term.value_ri[0] *= scale;
    term.value_ri[1] *= scale;
    if (!diagonal || completion == Completion::Hermitian) emit(term);
    std::swap(term.row, term.column);
    for (int &component : term.translation) component = -component;
    term.value_ri[1] = -term.value_ri[1];
    emit(term);
}

// Process grids that evaluate the k points. All groups have the same grid shape.
class KPointGrids
{
public:
    KPointGrids(const MpiCommHandler &comm, const BlacsCtxtHandler &world_grid,
                const KPointBlacsParallelContext *groups, const int n_kpoints)
        : grid(groups ? groups->blacs_h : world_grid),
          across(groups ? &groups->comm_kpoint_h : nullptr),
          group(groups ? groups->kpoint_group_id() : 0),
          kpoints(groups ? groups->process_shape().nprocs_kpoint : 1)
    {
        for (int ik = 0; ik != n_kpoints; ++ik)
            kpoints[groups ? groups->kpoint_owner(ik) : 0].push_back(ik);
        const std::array<int, 3> position{group, grid.myprow, grid.mypcol};
        std::vector<int> positions(3 * comm.nprocs);
        comm.allgather(position.data(), 3, positions.data(), 3);
        ranks_.resize(kpoints.size() * grid.nprows * grid.npcols);
        for (int rank = 0; rank != comm.nprocs; ++rank)
            ranks_[index(positions[3 * rank], positions[3 * rank + 1], positions[3 * rank + 2])] =
                rank;
    }

    int n_groups() const { return static_cast<int>(kpoints.size()); }
    int rank(const int in_group, const int prow, const int pcol) const
    {
        return ranks_[index(in_group, prow, pcol)];
    }
    // The k point of every group in one round, or -1 for a group that is done.
    std::vector<int> round(const std::size_t i) const
    {
        std::vector<int> result;
        for (const auto &list : kpoints) result.push_back(i < list.size() ? list[i] : -1);
        return result;
    }

    const BlacsCtxtHandler &grid;
    //! Ranks at the same grid position of all groups; null for a single grid.
    const MpiCommHandler *across;
    int group;
    std::vector<std::vector<int>> kpoints;

private:
    std::size_t index(const int in_group, const int prow, const int pcol) const
    {
        return (static_cast<std::size_t>(in_group) * grid.nprows + prow) * grid.npcols + pcol;
    }
    std::vector<int> ranks_;
};

// Sparse real-space operator with its elements spread over all ranks. All
// translations of an element are on one rank, at the grid position of the
// element. A Bloch sum therefore only moves summed elements between k groups.
class BlochOperator
{
public:
    BlochOperator(const MpiCommHandler &comm, const KPointGrids &grids, const ArrayDesc &desc,
                  const LibrpaLocalizedEntries &input, const Completion completion,
                  const int n_spinor)
        : grids_(grids), desc_(desc)
    {
        const int n_spatial = desc.m() / n_spinor;
        // Input indices run over the spinor first, wave-function blocks over the AO first.
        const auto position = [&](const int index)
        { return index % n_spinor * n_spatial + index / n_spinor; };
        const auto owner = [&](const LibrpaLocalizedEntry &entry)
        {
            const int row = position(entry.row), column = position(entry.column);
            return grids.rank((row + column) % grids.n_groups(), row / desc.mb() % desc.nprows(),
                              column / desc.nb() % desc.npcols());
        };
        std::vector<long long> counts(comm.nprocs, 0);
        const auto for_each_term = [&](const auto &emit)
        {
            for (std::size_t i = 0; i != input.n_entries; ++i)
                complete_entry(input.entries[i], completion, emit);
        };
        for_each_term([&](const LibrpaLocalizedEntry &entry) { ++counts[owner(entry)]; });
        auto entries = exchange(comm, counts, for_each_term, owner);

        // Local storage offset and lattice vector give a summation order that
        // does not depend on the number of ranks.
        std::map<Vector3_Order<int>, int> cells;
        for (const auto &entry : entries) cells.emplace(translation(entry), 0);
        for (auto &[cell, number] : cells)
        {
            number = static_cast<int>(cells_.size());
            cells_.push_back(cell);
        }
        struct Term
        {
            std::size_t offset;
            int cell;
            cplxdb value;
        };
        std::vector<Term> terms;
        terms.reserve(entries.size());
        for (const auto &entry : entries)
            terms.push_back({static_cast<std::size_t>(desc.indx_g2l_c(position(entry.column))) *
                                     desc.lld() +
                                 desc.indx_g2l_r(position(entry.row)),
                             cells.at(translation(entry)),
                             {entry.value_ri[0], entry.value_ri[1]}});
        std::vector<LibrpaLocalizedEntry>().swap(entries);
        std::sort(terms.begin(), terms.end(), [](const Term &a, const Term &b)
                  { return std::tie(a.offset, a.cell) < std::tie(b.offset, b.cell); });
        std::vector<long long> offsets;
        cell_.reserve(terms.size());
        value_.reserve(terms.size());
        for (const auto &term : terms)
        {
            if (offsets.empty() || offsets.back() != static_cast<long long>(term.offset))
            {
                offsets.push_back(term.offset);
                first_.push_back(value_.size());
            }
            cell_.push_back(term.cell);
            value_.push_back(term.value);
        }
        first_.push_back(value_.size());

        // Every group receives all elements of its local block in this order.
        counts_.assign(grids.n_groups(), static_cast<int>(offsets.size()));
        if (grids.across)
        {
            const int n = static_cast<int>(offsets.size());
            grids.across->allgather(&n, 1, counts_.data(), 1);
        }
        displacements_.assign(counts_.size() + 1, 0);
        for (std::size_t i = 0; i != counts_.size(); ++i)
            displacements_[i + 1] = displacements_[i] + counts_[i];
        offsets_.resize(displacements_.back());
        if (grids.across)
            MPI_Allgatherv(offsets.data(), static_cast<int>(offsets.size()), MPI_LONG_LONG,
                           offsets_.data(), counts_.data(), displacements_.data(), MPI_LONG_LONG,
                           grids.across->comm);
        else
            offsets_ = std::move(offsets);
    }

    // Collective over the groups. Sum e^{ik.R} M(R), or its derivative along one
    // Cartesian axis, for the k point of each group. An idle group gets no matrix.
    Matz sum(const std::vector<int> &kpoints, const PeriodicBoundaryData &pbc,
             const int derivative = -1) const
    {
        const long long n = static_cast<long long>(first_.size()) - 1;
        std::vector<int> send_counts, send_displacements;
        int n_active = 0;
        for (const int ik : kpoints)
        {
            send_displacements.push_back(static_cast<int>(n) * n_active);
            send_counts.push_back(ik < 0 ? 0 : static_cast<int>(n));
            n_active += ik >= 0;
        }
        std::vector<cplxdb> sums(n * n_active);
        for (std::size_t group = 0; group != kpoints.size(); ++group)
        {
            if (kpoints[group] < 0) continue;
            std::vector<cplxdb> weights;
            for (const auto &cell : cells_)
                weights.push_back(weight(pbc.kfrac_list[kpoints[group]], cell, pbc.latvec,
                                         derivative));
            cplxdb *target = sums.data() + send_displacements[group];
#pragma omp parallel for schedule(static)
            for (long long i = 0; i < n; ++i)
            {
                cplxdb value = 0.0;
                for (std::size_t term = first_[i]; term != first_[i + 1]; ++term)
                    value += weights[cell_[term]] * value_[term];
                target[i] = value;
            }
        }
        const bool active = kpoints[grids_.group] >= 0;
        if (grids_.across)
        {
            std::vector<int> receive_counts(counts_.size(), 0);
            if (active) receive_counts = counts_;
            std::vector<cplxdb> received(active ? offsets_.size() : 0);
            MPI_Alltoallv(sums.data(), send_counts.data(), send_displacements.data(),
                          mpi_datatype<cplxdb>::value, received.data(), receive_counts.data(),
                          displacements_.data(), mpi_datatype<cplxdb>::value,
                          grids_.across->comm);
            sums.swap(received);
        }
        if (!active) return {};
        auto result = init_local_mat<cplxdb>(desc_, MAJOR::COL);
        result.zero_out();
        for (std::size_t i = 0; i != offsets_.size(); ++i) result.ptr()[offsets_[i]] = sums[i];
        return result;
    }

private:
    static Vector3_Order<int> translation(const LibrpaLocalizedEntry &entry)
    {
        return {entry.translation[0], entry.translation[1], entry.translation[2]};
    }

    static cplxdb weight(const Vector3_Order<double> &k, const Vector3_Order<int> &r,
                         const Matrix3 &lattice, const int derivative)
    {
        const cplxdb phase = localized_operator::phase(k, r);
        if (derivative < 0) return phase;
        const std::array<double, 3> distance{
            r.x * lattice.e11 + r.y * lattice.e21 + r.z * lattice.e31,
            r.x * lattice.e12 + r.y * lattice.e22 + r.z * lattice.e32,
            r.x * lattice.e13 + r.y * lattice.e23 + r.z * lattice.e33};
        return phase * cplxdb(0.0, distance.at(derivative));
    }

    template <typename ForEach, typename Owner>
    static std::vector<LibrpaLocalizedEntry> exchange(const MpiCommHandler &comm,
                                                      const std::vector<long long> &counts,
                                                      const ForEach &for_each_term,
                                                      const Owner &owner)
    {
        std::vector<long long> receive_counts(comm.nprocs);
        MPI_Alltoall(counts.data(), 1, MPI_LONG_LONG, receive_counts.data(), 1, MPI_LONG_LONG,
                     comm.comm);
        const auto layout = [&](const std::vector<long long> &sizes, std::vector<int> &size,
                                std::vector<int> &begin)
        {
            long long total = 0;
            for (const long long n : sizes)
            {
                size.push_back(static_cast<int>(n));
                begin.push_back(static_cast<int>(total));
                total += n;
            }
            return total;
        };
        std::vector<int> send_size, send_begin, receive_size, receive_begin;
        const long long n_send = layout(counts, send_size, send_begin);
        const long long n_receive = layout(receive_counts, receive_size, receive_begin);
        std::vector<LibrpaLocalizedEntry> send, received;
        collective_all_stage(comm, "Native operator exchange",
                             [&]
                             {
                                 if (std::max(n_send, n_receive) > std::numeric_limits<int>::max())
                                     throw LIBRPA_RUNTIME_ERROR(
                                         "Native operator has too many entries on one rank");
                                 send.resize(n_send);
                                 received.resize(n_receive);
                             });
        auto next = send_begin;
        for_each_term([&](const LibrpaLocalizedEntry &entry)
                      { send[next[owner(entry)]++] = entry; });
        static_assert(std::is_trivially_copyable_v<LibrpaLocalizedEntry>);
        MPI_Datatype type;
        MPI_Type_contiguous(sizeof(LibrpaLocalizedEntry), MPI_BYTE, &type);
        MPI_Type_commit(&type);
        MPI_Alltoallv(send.data(), send_size.data(), send_begin.data(), type, received.data(),
                      receive_size.data(), receive_begin.data(), type, comm.comm);
        MPI_Type_free(&type);
        return received;
    }

    const KPointGrids &grids_;
    const ArrayDesc &desc_;
    std::vector<Vector3_Order<int>> cells_;
    // Terms of the i-th owned element: [first_[i], first_[i + 1]).
    std::vector<std::size_t> first_;
    std::vector<int> cell_;
    std::vector<cplxdb> value_;
    // Elements of the local block that each group sends.
    std::vector<int> counts_, displacements_;
    std::vector<long long> offsets_;
};

// Products in one complete eigenframe on one process grid.
class FrameProjector
{
public:
    FrameProjector(const BlacsCtxtHandler &grid, const int n, const int n_lower,
                   const ArrayDesc &pairs)
        : n_(n),
          n_lower_(n_lower),
          grid_(grid),
          operators(grid),
          bands_(grid),
          lower_bands_(grid),
          lower_orbitals_(grid),
          lower_pairs_(grid)
    {
        const int block = get_capped_blacs_block_size(n, wfc_gemm_block_size_opt, grid);
        operators.init(n, n, block, block, 0, 0);
        bands_.init(n, n, block, block, 0, 0);
        lower_bands_.init(n_lower, n, block, block, 0, 0);
        lower_orbitals_.init(n_lower, n, block, block, 0, 0);
        lower_pairs_.init(n_lower, n, pairs.mb(), pairs.nb(), 0, 0);
    }

    // Largest element of U^H X U - diagonal.
    double frame_residual(const Matz &x, const Matz &u, const std::vector<double> &diagonal) const
    {
        const auto xu = multiply(x, u);
        auto product = init_local_mat<cplxdb>(bands_, MAJOR::COL);
        ScalapackConnector::pgemm_f('C', 'N', n_, n_, n_, 1.0, u.ptr(), 1, 1, operators.desc,
                                    xu.ptr(), 1, 1, operators.desc, 0.0, product.ptr(), 1, 1,
                                    bands_.desc);
        for (int column = 0; column != bands_.n_loc(); ++column)
        {
            const int band = bands_.indx_l2g_c(column);
            const int row = bands_.indx_g2l_r(band);
            if (row >= 0) product(row, column) -= diagonal[band];
        }
        return maximum(product);
    }

    // Largest element of X - X^H.
    double hermiticity_residual(const Matz &x) const
    {
        auto difference = x.copy();
        ScalapackConnector::ptranc_f(n_, n_, 1.0, x.ptr(), 1, 1, operators.desc, -1.0,
                                     difference.ptr(), 1, 1, operators.desc);
        return maximum(difference);
    }

    // Rows [0, n_lower) of U^H X U.
    Matz lower_rows(const Matz &x, const Matz &u) const
    {
        auto left = init_local_mat<cplxdb>(lower_orbitals_, MAJOR::COL);
        ScalapackConnector::pgemm_f('C', 'N', n_lower_, n_, n_, 1.0, u.ptr(), 1, 1, operators.desc,
                                    x.ptr(), 1, 1, operators.desc, 0.0, left.ptr(), 1, 1,
                                    lower_orbitals_.desc);
        auto result = init_local_mat<cplxdb>(lower_bands_, MAJOR::COL);
        ScalapackConnector::pgemm_f('N', 'N', n_lower_, n_, n_, 1.0, left.ptr(), 1, 1,
                                    lower_orbitals_.desc, u.ptr(), 1, 1, operators.desc, 0.0,
                                    result.ptr(), 1, 1, lower_bands_.desc);
        return result;
    }

    // As above, and the largest imaginary part on the complete diagonal.
    Matz lower_rows(const Matz &x, const Matz &u, double &imaginary_diagonal) const
    {
        const auto xu = multiply(x, u);
        std::vector<double> diagonal(n_, 0.0);
        for (int column = 0; column != operators.n_loc(); ++column)
            for (int row = 0; row != operators.m_loc(); ++row)
                diagonal[operators.indx_l2g_c(column)] +=
                    (std::conj(u(row, column)) * xu(row, column)).imag();
        MPI_Allreduce(MPI_IN_PLACE, diagonal.data(), n_, MPI_DOUBLE, MPI_SUM, grid_.comm());
        imaginary_diagonal = 0.0;
        for (const double value : diagonal)
            imaginary_diagonal = std::max(imaginary_diagonal, finite_magnitude(value));
        auto result = init_local_mat<cplxdb>(lower_bands_, MAJOR::COL);
        ScalapackConnector::pgemm_f('C', 'N', n_lower_, n_, n_, 1.0, u.ptr(), 1, 1, operators.desc,
                                    xu.ptr(), 1, 1, operators.desc, 0.0, result.ptr(), 1, 1,
                                    lower_bands_.desc);
        return result;
    }

    // Rows [0, n_lower) of -E_i dS_ij + i (E_i - E_j) r_ij in the band frame.
    Matz overlap_terms(const Matz &ds, const Matz &r, const Matz &u,
                       const std::vector<double> &energies) const
    {
        auto result = lower_rows(ds, u);
        const auto position = lower_rows(r, u);
        for (int column = 0; column != lower_bands_.n_loc(); ++column)
            for (int row = 0; row != lower_bands_.m_loc(); ++row)
            {
                const double lower = energies[lower_bands_.indx_l2g_r(row)];
                const double upper = energies[lower_bands_.indx_l2g_c(column)];
                result(row, column) = -lower * result(row, column) +
                                      cplxdb(0.0, lower - upper) * position(row, column);
            }
        return result;
    }

    // Move the lower rows to the pair layout and store v(upper, lower).
    ComplexMatrix store(const Matz &velocity) const
    {
        auto moved = init_local_mat<cplxdb>(lower_pairs_, MAJOR::COL);
        ScalapackConnector::pgemr2d_f(n_lower_, n_, velocity.ptr(), 1, 1, lower_bands_.desc,
                                      moved.ptr(), 1, 1, lower_pairs_.desc, grid_.ictxt);
        ComplexMatrix result(lower_pairs_.n_loc(), lower_pairs_.m_loc(), false);
        for (int upper = 0; upper != result.nr; ++upper)
            for (int lower = 0; lower != result.nc; ++lower)
                result(upper, lower) = std::conj(moved(lower, upper));
        return result;
    }

    static double maximum(const Matz &matrix)
    {
        double result = 0.0;
        for (std::size_t i = 0; i != matrix.size(); ++i)
            result = std::max(result, finite_magnitude(std::abs(matrix.ptr()[i])));
        return result;
    }

private:
    // MPI_MAX must see a failed value, and NaN has no order.
    static double finite_magnitude(const double value)
    {
        return std::isfinite(value) ? std::abs(value) : std::numeric_limits<double>::max();
    }

    Matz multiply(const Matz &x, const Matz &u) const
    {
        auto result = init_local_mat<cplxdb>(operators, MAJOR::COL);
        ScalapackConnector::pgemm_f('N', 'N', n_, n_, n_, 1.0, x.ptr(), 1, 1, operators.desc,
                                    u.ptr(), 1, 1, operators.desc, 0.0, result.ptr(), 1, 1,
                                    operators.desc);
        return result;
    }

    int n_, n_lower_;
    const BlacsCtxtHandler &grid_;

public:
    //! Layout of the AO operators and of the frame U (AO rows, band columns).
    ArrayDesc operators;

private:
    ArrayDesc bands_, lower_bands_, lower_orbitals_, lower_pairs_;
};

// Stack the spinor components of the band x AO blocks into one AO x band frame.
Matz load_frame(const MeanField &mf, const int spin, const int ik, const MpiCommHandler &comm,
                const BlacsCtxtHandler &grid, const ArrayDesc *desc_wfc, const ArrayDesc &desc)
{
    const int nao = mf.get_n_aos(), n = mf.get_n_states();
    auto frame = init_local_mat<cplxdb>(desc, MAJOR::COL);
    const cplxdb unused = 0.0;
    for (int spinor = 0; spinor < mf.get_n_spinor(); ++spinor)
    {
        const auto *wfc = mf.find_wfc(spin, spinor, ik);
        const bool present = wfc != nullptr && wfc->size != 0;
        ArrayDesc source(grid);
        if (desc_wfc)
            source = *desc_wfc;
        else
        {
            const int owner = find_mpi_owner_rank(present, comm.comm);
            if (owner < 0)
                throw LIBRPA_RUNTIME_ERROR("G0W0 native velocity is missing a SCF spinor block");
            const auto [prow, pcol] = grid.get_pcoord(owner);
            source.init(nao, n, nao, n, prow, pcol);
        }
        ScalapackConnector::pgemr2d_f(nao, n, present ? wfc->c : &unused, 1, 1, source.desc,
                                      frame.ptr(), spinor * nao + 1, 1, desc.desc, grid.ictxt);
    }
    return frame;
}

void check_input(const MeanField &mf, const PeriodicBoundaryData &pbc, const ArrayDesc *desc_wfc,
                 const std::vector<int> &kpoints, const LibrpaDistributedVelocityInput &input)
{
    const int n = mf.get_n_states(), nk = mf.get_n_kpoints(), ns = mf.get_n_spins();
    const int nao = mf.get_n_aos(), nspinor = mf.get_n_spinor();
    const bool collinear = nspinor == 1 && (ns == 1 || ns == 2);
    const bool spinor = nspinor == 2 && ns == 1;
    if ((!collinear && !spinor) || n <= 0 || nao * nspinor != n)
        throw LIBRPA_RUNTIME_ERROR(
            "G0W0 native velocity requires one/two collinear spins or one two-component "
            "spinor channel and complete AO-spinor/band frames");
    if (nk <= 0 || static_cast<int>(pbc.kfrac_list.size()) != nk ||
        static_cast<int>(pbc.weight_k.size()) != nk || nk != pbc.get_n_cells_bvk())
        throw LIBRPA_RUNTIME_ERROR("G0W0 native velocity requires the full SCF k mesh");
    for (const double weight : pbc.weight_k)
        if (!std::isfinite(weight) || std::abs(weight - 1.0 / nk) > 1e-8)
            throw LIBRPA_RUNTIME_ERROR(
                "G0W0 native velocity k weights disagree with the full mesh");
    for (int spin = 0; spin < ns; ++spin)
        for (int ik = 0; ik < nk; ++ik)
            for (int band = 0; band < n; ++band)
                if (!std::isfinite(mf.get_eigenvals()[spin](ik, band)))
                    throw LIBRPA_RUNTIME_ERROR(
                        "G0W0 native velocity found a non-finite eigenvalue");
    const int n_bands_local = desc_wfc ? desc_wfc->n_loc() : n;
    const int n_aos_local = desc_wfc ? desc_wfc->m_loc() : nao;
    for (int spin = 0; spin < ns; ++spin)
        for (int component = 0; component < nspinor; ++component)
            for (const int ik : kpoints)
            {
                const auto *wfc = mf.find_wfc(spin, component, ik);
                const bool present = wfc != nullptr && wfc->size != 0;
                const bool required = desc_wfc && n_bands_local > 0 && n_aos_local > 0;
                if (present ? wfc->nr != n_bands_local || wfc->nc != n_aos_local : required)
                    throw LIBRPA_RUNTIME_ERROR(
                        "G0W0 native velocity found a partial SCF spinor block");
            }
    if (input.dimension != n || input.n_spins != ns || !input.hamiltonian)
        throw LIBRPA_INVALID_ARGUMENT("Native operators do not match the complete SCF frame");
    const auto check_entries = [n](const LibrpaLocalizedEntries &list)
    {
        if (list.n_entries > 0 && !list.entries)
            throw LIBRPA_INVALID_ARGUMENT("Native operator entries are missing");
        for (std::size_t i = 0; i != list.n_entries; ++i)
        {
            const auto &entry = list.entries[i];
            if (entry.row < 0 || entry.row >= n || entry.column < 0 || entry.column >= n ||
                !std::isfinite(entry.value_ri[0]) || !std::isfinite(entry.value_ri[1]))
                throw LIBRPA_INVALID_ARGUMENT(
                    "Native operator entry has an invalid index or a non-finite value");
        }
    };
    for (int spin = 0; spin < ns; ++spin) check_entries(input.hamiltonian[spin]);
    check_entries(input.overlap);
    for (const auto &position : input.position) check_entries(position);
}
}  // namespace

librpa_int::NativeVelocityResult librpa_int::build_native_velocity(
    const MeanField &mf, const PeriodicBoundaryData &pbc, const MpiCommHandler &comm,
    const BlacsCtxtHandler &world_grid, const KPointBlacsParallelContext *kpoint_groups,
    const ArrayDesc *desc_wfc, const LibrpaDistributedVelocityInput &local_input,
    const bool all_pairs)
{
    const int n = mf.get_n_states(), nk = mf.get_n_kpoints(), ns = mf.get_n_spins();
    const KPointGrids grids(comm, world_grid, kpoint_groups, nk);
    const auto &local_kpoints = grids.kpoints[grids.group];
    collective_all_stage(comm, "G0W0 native velocity input",
                         [&] { check_input(mf, pbc, desc_wfc, local_kpoints, local_input); });

    NativeVelocityResult result;
    auto &velocity = result.velocity;
    velocity.pairs = headwing_pair_desc(n, grids.grid, kpoint_groups != nullptr);
    velocity.n_lower = all_pairs ? n : std::max(1, headwing_lower_band_count(mf));
    velocity.kpoints = local_kpoints;
    velocity.blocks.assign(ns, std::vector<std::vector<ComplexMatrix>>(
                                   nk, std::vector<ComplexMatrix>(3)));

    const FrameProjector projector(grids.grid, n, velocity.n_lower, velocity.pairs);
    const auto &desc = projector.operators;
    const auto distribute = [&](const LibrpaLocalizedEntries &entries, const Completion completion)
    { return BlochOperator(comm, grids, desc, entries, completion, mf.get_n_spinor()); };
    const auto overlap = distribute(local_input.overlap, Completion::Hermitian);
    std::vector<BlochOperator> positions, hamiltonians;
    for (const auto &position : local_input.position)
        positions.push_back(distribute(position, Completion::Position));
    for (int spin = 0; spin < ns; ++spin)
        hamiltonians.push_back(distribute(local_input.hamiltonian[spin], Completion::None));

    // Input row of a local operator row, to find the completed triangle of r.
    const int nao = mf.get_n_aos(), nspinor = mf.get_n_spinor();
    const auto input_index = [&](const int index)
    { return index % nao * nspinor + index / nao; };

    std::vector<std::array<double, 4>> residuals(static_cast<std::size_t>(ns) * nk, {0, 0, 0, 0});
    std::size_t n_rounds = 0;
    for (const auto &list : grids.kpoints) n_rounds = std::max(n_rounds, list.size());
    for (std::size_t i = 0; i != n_rounds; ++i)
    {
        // Every group joins the operator sums; a group without a k point skips the rest.
        const auto round = grids.round(i);
        const int ik = round[grids.group];
        const bool active = ik >= 0;
        std::vector<Matz> frames(ns);
        std::vector<std::vector<double>> energies(ns);
        std::vector<std::array<Matz, 3>> overlap_terms(ns);
        {
            const auto s = overlap.sum(round, pbc);
            for (int spin = 0; active && spin < ns; ++spin)
            {
                frames[spin] = load_frame(mf, spin, ik, comm, grids.grid, desc_wfc, desc);
                for (int band = 0; band < n; ++band)
                    energies[spin].push_back(mf.get_eigenvals()[spin](ik, band));
                residuals[spin * nk + ik][0] =
                    projector.frame_residual(s, frames[spin], std::vector<double>(n, 1.0));
            }
        }
        for (int axis = 0; axis < 3; ++axis)
        {
            const auto ds = overlap.sum(round, pbc, axis);
            auto r = positions[axis].sum(round, pbc);
            if (!active) continue;
            for (int column = 0; column != desc.n_loc(); ++column)
                for (int row = 0; row != desc.m_loc(); ++row)
                    if (input_index(desc.indx_l2g_r(row)) >= input_index(desc.indx_l2g_c(column)))
                        r(row, column) -= cplxdb(0.0, 1.0) * ds(row, column);
            for (int spin = 0; spin < ns; ++spin)
                overlap_terms[spin][axis] =
                    projector.overlap_terms(ds, r, frames[spin], energies[spin]);
        }
        for (int spin = 0; spin < ns; ++spin)
        {
            const auto h = hamiltonians[spin].sum(round, pbc);
            if (active)
            {
                auto &residual = residuals[spin * nk + ik];
                residual[1] = projector.frame_residual(h, frames[spin], energies[spin]);
                residual[2] = projector.hermiticity_residual(h);
            }
            for (int axis = 0; axis < 3; ++axis)
            {
                const auto dh = hamiltonians[spin].sum(round, pbc, axis);
                if (!active) continue;
                // dS is Hermitian by construction, so only dH can make the diagonal complex.
                double imaginary_diagonal = 0.0;
                auto v = projector.lower_rows(dh, frames[spin], imaginary_diagonal);
                v += overlap_terms[spin][axis];
                auto &residual = residuals[spin * nk + ik][3];
                residual = std::max(residual, imaginary_diagonal);
                if (FrameProjector::maximum(v) == std::numeric_limits<double>::max())
                    residual = std::numeric_limits<double>::max();
                velocity.blocks[spin][ik][axis] = projector.store(v);
            }
        }
    }

    comm.allreduce(MPI_IN_PLACE, residuals.front().data(), static_cast<int>(4 * residuals.size()),
                   MPI_MAX);
    for (const auto &residual : residuals)
        for (int i = 0; i < 4; ++i)
            result.residuals[i] = std::max(result.residuals[i], residual[i]);
    collective_all_stage(
        comm, "G0W0 native velocity frame",
        [&]
        {
            if (!comm.is_root()) return;
            for (int spin = 0; spin < ns; ++spin)
                for (int ik = 0; ik < nk; ++ik)
                {
                    const auto &residual = residuals[spin * nk + ik];
                    if (residual[0] <= 1e-6 && residual[1] <= 1e-4 / HA2EV &&
                        residual[2] <= 1e-4 / HA2EV && residual[3] <= 1e-8)
                        continue;
                    std::ostringstream message;
                    message << std::scientific << "spin=" << spin << " k=" << ik
                            << " metric=" << residual[0] << " frame_Ha=" << residual[1]
                            << " hermiticity_Ha=" << residual[2]
                            << " diagonal_imag_HaBohr=" << residual[3];
                    throw LIBRPA_RUNTIME_ERROR(message.str());
                }
        });
    return result;
}
