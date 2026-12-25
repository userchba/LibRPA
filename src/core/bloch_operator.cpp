#include "bloch_operator.h"

#include <algorithm>
#include <limits>
#include <map>
#include <numeric>
#include <tuple>
#include <type_traits>

#include "../math/localized_operator.h"
#include "../math/scalapack_connector.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../mpi/collective_stage.h"
#include "../utils/error.h"
#include "meanfield_mpi.h"

namespace librpa_int
{
namespace
{

static_assert(std::is_trivially_copyable_v<LibrpaLocalizedEntry>);

// Contiguous bytes of one trivially copyable type.
class ByteType
{
public:
    explicit ByteType(const std::size_t size)
    {
        MPI_Type_contiguous(static_cast<int>(size), MPI_BYTE, &type);
        MPI_Type_commit(&type);
    }
    ~ByteType() { MPI_Type_free(&type); }
    ByteType(const ByteType &) = delete;
    ByteType &operator=(const ByteType &) = delete;
    MPI_Datatype type;
};

Vector3_Order<int> translation(const LibrpaLocalizedEntry &entry)
{
    return {entry.translation[0], entry.translation[1], entry.translation[2]};
}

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
    LibrpaLocalizedEntry partner = entry;
    std::swap(partner.row, partner.column);
    for (int &component : partner.translation) component = -component;
    partner.value_ri[1] = -partner.value_ri[1];
    if (completion == Completion::AntiHermitian || completion == Completion::AddAdjoint)
    {
        emit(entry);
        if (completion == Completion::AntiHermitian)
            for (double &value : partner.value_ri) value = -value;
        emit(partner);
        return;
    }
    if (entry.column < entry.row) return;
    const bool diagonal = entry.row == entry.column;
    const double scale = diagonal && completion == Completion::Hermitian ? 0.5 : 1.0;
    LibrpaLocalizedEntry term = entry;
    for (double &value : term.value_ri) value *= scale;
    for (double &value : partner.value_ri) value *= scale;
    if (!diagonal || completion == Completion::Hermitian) emit(term);
    emit(partner);
}

template <typename ForEach, typename Owner>
std::vector<LibrpaLocalizedEntry> exchange(const MpiCommHandler &comm,
                                           const std::vector<long long> &counts,
                                           const ForEach &for_each_term, const Owner &owner,
                                           EntryRoute &route)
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
    const long long n_send = layout(counts, route.send_size, route.send_begin);
    const long long n_receive = layout(receive_counts, route.receive_size, route.receive_begin);
    std::vector<LibrpaLocalizedEntry> send, received;
    collective_all_stage(comm, "Native operator exchange",
                         [&]
                         {
                             if (std::max(n_send, n_receive) > std::numeric_limits<int>::max())
                                 throw LIBRPA_RUNTIME_ERROR(
                                     "Native operator has too many entries on one rank");
                             send.resize(n_send);
                             received.resize(n_receive);
                             route.position.reserve(n_send);
                         });
    auto next = route.send_begin;
    for_each_term(
        [&](const LibrpaLocalizedEntry &entry)
        {
            route.position.push_back(next[owner(entry)]++);
            send[route.position.back()] = entry;
        });
    const ByteType entry(sizeof(LibrpaLocalizedEntry));
    MPI_Alltoallv(send.data(), route.send_size.data(), route.send_begin.data(), entry.type,
                  received.data(), route.receive_size.data(), route.receive_begin.data(),
                  entry.type, comm.comm);
    return received;
}

}  // namespace

void check_entries(const LibrpaLocalizedEntries &list, const int dimension)
{
    if (list.n_entries > 0 && !list.entries)
        throw LIBRPA_INVALID_ARGUMENT("Native operator entries are missing");
    for (std::size_t i = 0; i != list.n_entries; ++i)
    {
        const auto &entry = list.entries[i];
        if (entry.row < 0 || entry.row >= dimension || entry.column < 0 ||
            entry.column >= dimension || !std::isfinite(entry.value_ri[0]) ||
            !std::isfinite(entry.value_ri[1]))
            throw LIBRPA_INVALID_ARGUMENT(
                "Native operator entry has an invalid index or a non-finite value");
    }
}

SparseOperator::SparseOperator(const LibrpaLocalizedEntries &input, const MpiCommHandler &comm)
{
    std::map<Vector3_Order<int>, bool> cells;
    for (std::size_t i = 0; i != input.n_entries; ++i)
    {
        const auto &entry = input.entries[i];
        cells[translation(entry)] = true;
        if (entry.value_ri[0] != 0.0 || entry.value_ri[1] != 0.0) entries.push_back(entry);
    }
    std::vector<int> local;
    for (const auto &[r, present] : cells) local.insert(local.end(), {r.x, r.y, r.z});
    const int count = static_cast<int>(local.size());
    std::vector<int> counts(comm.nprocs), begin(comm.nprocs + 1, 0);
    comm.allgather(&count, 1, counts.data(), 1);
    std::partial_sum(counts.begin(), counts.end(), begin.begin() + 1);
    std::vector<int> all(begin.back());
    MPI_Allgatherv(local.data(), count, MPI_INT, all.data(), counts.data(), begin.data(), MPI_INT,
                   comm.comm);
    for (std::size_t i = 0; i != all.size(); i += 3)
        cells[{all[i], all[i + 1], all[i + 2]}] = true;
    for (const auto &[r, present] : cells) translations.push_back(r);
}

BlockGather::BlockGather(const SparseOperator &input, const int dimension,
                         const MpiCommHandler &comm)
    : comm_(comm), dimension_(dimension)
{
    for (const auto &entry : input.entries) blocks_[translation(entry)].push_back(entry);
}

Matz BlockGather::operator()(const Vector3_Order<int> &r) const
{
    static const std::vector<LibrpaLocalizedEntry> none;
    const auto found = blocks_.find(r);
    const auto &local = found == blocks_.end() ? none : found->second;
    const int count = static_cast<int>(local.size());
    std::vector<int> counts(comm_.nprocs), begin(comm_.nprocs + 1, 0);
    MPI_Gather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm_.comm);
    std::partial_sum(counts.begin(), counts.end(), begin.begin() + 1);
    std::vector<LibrpaLocalizedEntry> all(begin.back());
    const ByteType entry(sizeof(LibrpaLocalizedEntry));
    MPI_Gatherv(local.data(), count, entry.type, all.data(), counts.data(), begin.data(),
                entry.type, 0, comm_.comm);
    if (!comm_.is_root()) return Matz(0, 0, MAJOR::ROW);
    Matz block(dimension_, dimension_, MAJOR::ROW);
    for (const auto &item : all)
        block(item.row, item.column) += cplxdb(item.value_ri[0], item.value_ri[1]);
    return block;
}

KPointGrids::KPointGrids(const MpiCommHandler &comm, const BlacsCtxtHandler &world_grid,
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
        ranks_[index(positions[3 * rank], positions[3 * rank + 1], positions[3 * rank + 2])] = rank;
}

int KPointGrids::n_rounds() const
{
    std::size_t result = 0;
    for (const auto &list : kpoints) result = std::max(result, list.size());
    return static_cast<int>(result);
}

std::vector<int> KPointGrids::round(const std::size_t i) const
{
    std::vector<int> result;
    for (const auto &list : kpoints) result.push_back(i < list.size() ? list[i] : -1);
    return result;
}

BlochOperator::BlochOperator(const MpiCommHandler &comm, const KPointGrids &grids,
                             const ArrayDesc &desc, const LibrpaLocalizedEntries &input,
                             const Completion completion, const int n_spinor)
    : comm_(comm), grids_(grids), desc_(desc)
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
    auto entries = exchange(comm, counts, for_each_term, owner, route_);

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
        int cell, entry;
        cplxdb value;
    };
    std::vector<Term> terms;
    terms.reserve(entries.size());
    for (const auto &entry : entries)
        terms.push_back({static_cast<std::size_t>(desc.indx_g2l_c(position(entry.column))) *
                                 desc.lld() +
                             desc.indx_g2l_r(position(entry.row)),
                         cells.at(translation(entry)),
                         static_cast<int>(terms.size()),
                         {entry.value_ri[0], entry.value_ri[1]}});
    std::vector<LibrpaLocalizedEntry>().swap(entries);
    std::sort(terms.begin(), terms.end(), [](const Term &a, const Term &b)
              { return std::tie(a.offset, a.cell) < std::tie(b.offset, b.cell); });
    std::vector<long long> offsets;
    cell_.reserve(terms.size());
    value_.reserve(terms.size());
    term_.resize(terms.size());
    for (const auto &term : terms)
    {
        term_[term.entry] = static_cast<int>(value_.size());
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

Matz BlochOperator::sum(const std::vector<int> &kpoints,
                        const std::vector<Vector3_Order<double>> &kfrac, const Matrix3 &lattice,
                        const int derivative) const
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
            weights.push_back(bloch_weight(kfrac[kpoints[group]], cell, lattice, derivative));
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

std::vector<cplxdb> BlochOperator::at_entries(
    const std::map<int, Matz> &matrices, const std::vector<Vector3_Order<double>> &kfrac) const
{
    const long long n = static_cast<long long>(first_.size()) - 1;
    std::vector<cplxdb> sums(value_.size());
    for (int i = 0; i != grids_.n_rounds(); ++i)
    {
        const std::vector<int> kpoints = grids_.round(i);
        // Each active group sends its local block to the owners of the terms.
        std::vector<cplxdb> elements(kpoints[grids_.group] >= 0 ? offsets_.size() : 0);
        for (std::size_t j = 0; j != elements.size(); ++j)
            elements[j] = matrices.at(kpoints[grids_.group]).ptr()[offsets_[j]];
        std::vector<int> receive_counts, receive_displacements;
        int n_active = 0;
        for (const int ik : kpoints)
        {
            receive_displacements.push_back(static_cast<int>(n) * n_active);
            receive_counts.push_back(ik < 0 ? 0 : static_cast<int>(n));
            n_active += ik >= 0;
        }
        if (grids_.across)
        {
            const std::vector<int> send_counts =
                elements.empty() ? std::vector<int>(counts_.size(), 0) : counts_;
            std::vector<cplxdb> received(n * n_active);
            MPI_Alltoallv(elements.data(), send_counts.data(), displacements_.data(),
                          mpi_datatype<cplxdb>::value, received.data(), receive_counts.data(),
                          receive_displacements.data(), mpi_datatype<cplxdb>::value,
                          grids_.across->comm);
            elements.swap(received);
        }
        for (std::size_t group = 0; group != kpoints.size(); ++group)
        {
            if (kpoints[group] < 0) continue;
            std::vector<cplxdb> weights;
            const auto &k = kfrac[kpoints[group]];
            for (const auto &cell : cells_)
                weights.push_back(std::conj(localized_operator::phase(k, cell)));
            const cplxdb *source = elements.data() + receive_displacements[group];
#pragma omp parallel for schedule(static)
            for (long long element = 0; element < n; ++element)
                for (std::size_t term = first_[element]; term != first_[element + 1]; ++term)
                    sums[term] += weights[cell_[term]] * source[element];
        }
    }
    std::vector<cplxdb> outgoing(term_.size()), incoming(route_.position.size());
    for (std::size_t i = 0; i != outgoing.size(); ++i) outgoing[i] = sums[term_[i]];
    MPI_Alltoallv(outgoing.data(), route_.receive_size.data(), route_.receive_begin.data(),
                  mpi_datatype<cplxdb>::value, incoming.data(), route_.send_size.data(),
                  route_.send_begin.data(), mpi_datatype<cplxdb>::value, comm_.comm);
    std::vector<cplxdb> result(incoming.size());
    for (std::size_t i = 0; i != result.size(); ++i) result[i] = incoming[route_.position[i]];
    return result;
}

double BlochOperator::largest_element() const
{
    double result = 0.0;
    for (std::size_t i = 0; i + 1 < first_.size(); ++i)
        for (std::size_t term = first_[i]; term != first_[i + 1];)
        {
            const int cell = cell_[term];
            cplxdb value = 0.0;
            for (; term != first_[i + 1] && cell_[term] == cell; ++term) value += value_[term];
            result = std::max(result, std::abs(value));
        }
    return result;
}

cplxdb bloch_weight(const Vector3_Order<double> &k, const Vector3_Order<int> &r,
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

}  // namespace librpa_int
