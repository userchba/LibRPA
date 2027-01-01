#include "abf_transform.h"

#include <algorithm>
#include <cstdlib>
#include <array>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../math/la_connector.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../utils/error.h"
#include "state_layout.h"

namespace librpa_int
{
AbfTransform::AbfTransform(const BlacsCtxtHandler &grid, const int n_compressed, const int n_full)
    : desc(grid)
{
    // One block size for both axes, so that products with square matrices need no copy.
    int target_block = 128;
    if (const char *env = std::getenv("LIBRPA_ABF_BLOCK")) {
        int v = std::atoi(env);
        if (v >= 32 && v <= 4096) target_block = v;
    }
    const int block = get_capped_blacs_block_size(n_compressed, target_block, grid);
    desc.init(n_compressed, n_full, block, block, 0, 0);
}

Matz AbfTransform::on(const ArrayDesc &target, const Vector3_Order<double> &q) const
{
    if (target.m() != desc.m() || target.n() != desc.n())
        throw std::invalid_argument("The auxiliary transformation has another shape");
    if (!tiles.count(q) && (real_tiles.count(q) || sparse_real_tiles.count(q)))
    {
        const Matd real = on_real(target, q);
        Matz result(real.nr(), real.nc(), MAJOR::COL);
        const std::size_t n = real.size();
        const double *src = real.ptr();
        auto *dst = result.ptr();
#pragma omp parallel for schedule(static) if(n >= 65536)
        for (std::size_t k = 0; k < n; ++k) dst[k] = src[k];
        return result;
    }
    const Matz &tile = tiles.at(q);
    if (target.ictxt() == desc.ictxt())
    {
        if (target.mb() != desc.mb() || target.nb() != desc.nb())
            throw std::invalid_argument("The auxiliary transformation has another block size");
        return tile;
    }

    // The first rank of a grid is its label in the common grid.
    int label = desc.myid();
    MPI_Bcast(&label, 1, MPI_INT, 0, target.comm());
    std::vector<int> labels(desc.nprocs());
    MPI_Allgather(&label, 1, MPI_INT, labels.data(), 1, MPI_INT, desc.comm());
    auto result = init_local_mat<cplxdb>(target, MAJOR::COL);
    for (const int grid : std::set<int>(labels.begin(), labels.end()))
    {
        const bool mine = grid == label;
        redistribute_matrix(desc.m(), desc.n(), tile.ptr(), &desc, mine ? result.ptr() : nullptr,
                            mine ? &target : nullptr, desc.ictxt());
    }
    return result;
}

Matd AbfTransform::on_real(const ArrayDesc &target, const Vector3_Order<double> &q) const
{
    if (target.m() != desc.m() || target.n() != desc.n())
        throw std::invalid_argument("The auxiliary transformation has another shape");
    Matd materialized;
    const Matd *tile_ptr = nullptr;
    if (real_tiles.count(q))
        tile_ptr = &real_tiles.at(q);
    else if (sparse_real_tiles.count(q))
    {
        materialized = init_local_mat<double>(desc, MAJOR::COL);
        sparse_real_tiles.at(q).materialize_full(materialized.ptr(), std::max(1, desc.lld()));
        tile_ptr = &materialized;
    }
    else
        throw std::out_of_range("AbfTransform::on_real: missing real tile for q point");
    const Matd &tile = *tile_ptr;
    if (target.ictxt() == desc.ictxt())
    {
        if (target.mb() != desc.mb() || target.nb() != desc.nb())
            throw std::invalid_argument("The auxiliary transformation has another block size");
        return tile;
    }

    int label = desc.myid();
    MPI_Bcast(&label, 1, MPI_INT, 0, target.comm());
    std::vector<int> labels(desc.nprocs());
    MPI_Allgather(&label, 1, MPI_INT, labels.data(), 1, MPI_INT, desc.comm());
    auto result = init_local_mat<double>(target, MAJOR::COL);
    int dummy[9]{};
    dummy[1] = -1;
    for (const int grid : std::set<int>(labels.begin(), labels.end()))
    {
        const bool mine = grid == label;
        ScalapackConnector::pgemr2d_f(desc.m(), desc.n(), tile.ptr(), 1, 1, desc.desc,
                                      mine ? result.ptr() : nullptr, 1, 1,
                                      mine ? target.desc : dummy, desc.ictxt());
    }
    return result;
}

AbfTransform restore_symmetry_rectangular_q_map(
    const AbfTransform &input, const PeriodicBoundaryData &pbc, const SymmetryQPointView &view,
    const SymmetryContext &context, const AtomicBasis &compressed, const AtomicBasis &full)
{
    if (input.desc.m() != as_int(compressed.nb_total) || input.desc.n() != as_int(full.nb_total))
        throw LIBRPA_RUNTIME_ERROR("rectangular q restore has wrong basis dimensions");
    const auto fractional = [&](const Vector3_Order<double> &q)
    { return Vector3_Order<double>{pbc.latvec * q}; };
    const auto match = [&](const Vector3_Order<double> &q)
    {
        return std::find_if(input.tiles.begin(), input.tiles.end(), [&](const auto &entry)
                            { return same_fractional_kpoint(fractional(entry.first), q, 1e-8); });
    };

    // The action of one symmetry operation on a basis.
    struct Side
    {
        ArrayDesc desc;
        std::vector<SpeciesBasisLayout> layouts;
        std::map<atom_t, size_t> counts;
    };
    const auto side = [&](const AtomicBasis &basis)
    {
        Side result{input.desc, basis.build_species_basis_layouts(context.atom_to_type),
                    basis.get_atom_nb_map()};
        result.desc.init(basis.nb_total, basis.nb_total, input.desc.mb(), input.desc.nb(), 0, 0);
        return result;
    };
    const Side left = side(compressed), right = side(full);
    const auto rotation = [&](const Side &s, const SymmetryKStarMember &member,
                              const Vector3_Order<double> &source,
                              const Vector3_Order<double> &target)
    {
        return build_symmetry_kspace_operator_transform_tile(
            context, s.layouts, member, s.counts, source, member.time_reversal, &target, s.desc);
    };
    const auto multiply = [&](const char trans_a, const char trans_b, const Matz &a,
                              const ArrayDesc &desc_a, const Matz &b, const ArrayDesc &desc_b)
    {
        auto c = init_local_mat<cplxdb>(input.desc, MAJOR::COL);
        const int contracted = trans_a == 'N' ? desc_a.n() : desc_a.m();
        LaConnector::pgemm(trans_a, trans_b, input.desc.m(), input.desc.n(), contracted, cplxdb(1),
                           a.ptr(), 1, 1, desc_a, b.ptr(), 1, 1, desc_b, cplxdb(0), c.ptr(), 1, 1,
                           input.desc);
        return c;
    };
    const auto conjugate_if = [](const bool condition, const Matz &a)
    {
        if (!condition) return a;
        auto result = a.copy();
        result.conj();
        return result;
    };

    AbfTransform result;
    result.desc = input.desc;
    for (const auto &q : view.representatives)
    {
        const auto source = match(fractional(q));
        if (source == input.tiles.end())
            throw LIBRPA_RUNTIME_ERROR("rectangular q restore is missing a representative");
        const auto &star =
            find_symmetry_kstar_for_kpoint(context.kstars, fractional(q), "rectangular q restore");
        const auto find_member = [&](const Vector3_Order<double> &k)
        {
            const auto member = std::find_if(
                star.members.rbegin(), star.members.rend(),
                [&](const auto &entry) { return same_fractional_kpoint(entry.k_bz, k, 1e-8); });
            if (member == star.members.rend())
                throw LIBRPA_RUNTIME_ERROR("rectangular q restore misses a star member");
            return *member;
        };
        // U at the representative of the star: A^dagger U B, then A U B^dagger for a member.
        const auto source_member = find_member(fractional(q));
        const auto source_fractional = fractional(source->first);
        const auto canonical = multiply(
            'N', 'N',
            multiply('C', 'N', rotation(left, source_member, star.k_ibz, source_fractional),
                     left.desc, conjugate_if(source_member.time_reversal, source->second),
                     input.desc),
            input.desc, rotation(right, source_member, star.k_ibz, source_fractional), right.desc);
        for (const auto &target : view.members.at(q))
        {
            const auto target_member = find_member(fractional(target));
            // Use the existing full-grid keys, including their reciprocal gauge.
            const auto key = std::find_if(
                pbc.klist_full.begin(), pbc.klist_full.end(), [&](const auto &k)
                { return same_fractional_kpoint(fractional(k), fractional(target), 1e-8); });
            if (key == pbc.klist_full.end())
                throw LIBRPA_RUNTIME_ERROR(
                    "rectangular q restore targets an unavailable full-grid point");
            auto restored = conjugate_if(
                target_member.time_reversal,
                multiply('N', 'C',
                         multiply('N', 'N',
                                  rotation(left, target_member, star.k_ibz, fractional(*key)),
                                  left.desc, canonical, input.desc),
                         input.desc, rotation(right, target_member, star.k_ibz, fractional(*key)),
                         right.desc));
            const auto original = match(fractional(target));
            // Largest deviation from the input, scale of the input, number of non-finite values.
            std::array<double, 3> check{0.0, 1.0, 0.0};
            if (original != input.tiles.end())
            {
                for (std::size_t i = 0; i < restored.size(); ++i)
                {
                    const auto given = original->second.ptr()[i];
                    check[0] = std::max(check[0], std::abs(restored.ptr()[i] - given));
                    check[1] = std::max(check[1], std::abs(given));
                }
                restored = original->second;
            }
            for (std::size_t i = 0; i < restored.size(); ++i)
                if (!std::isfinite(std::abs(restored.ptr()[i]))) check[2] = 1.0;
            MPI_Allreduce(MPI_IN_PLACE, check.data(), 3, MPI_DOUBLE, MPI_MAX, input.desc.comm());
            if (check[2] != 0.0)
                throw LIBRPA_RUNTIME_ERROR(
                    "rectangular q restore contains non-finite coefficients");
            if (check[0] > 2e-7 * check[1])
                throw LIBRPA_RUNTIME_ERROR(
                    "auxiliary compression violates the supplied q-star symmetry");
            if (!result.tiles.emplace(*key, std::move(restored)).second)
                throw LIBRPA_RUNTIME_ERROR("rectangular q restore has a duplicate target");
        }
    }
    if (as_int(result.tiles.size()) != pbc.get_n_cells_bvk())
        throw LIBRPA_RUNTIME_ERROR("rectangular q restore does not cover the full grid");
    return result;
}
}  // namespace librpa_int
