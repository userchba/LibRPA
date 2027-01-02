#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "abf_transform.h"
#include "atomic_basis.h"
#include "pbc.h"

#if __has_include(<gdla/contractions/detail/AtomPair_Device.h>)
#include <gdla/contractions/detail/AtomPair_Device.h>
#endif
#if __has_include(<gdla/contractions/detail/periodic_chi_stars.hpp>)
#include <gdla/contractions/periodic_chi0.hpp>
#endif

namespace librpa_int
{

#if __has_include(<gdla/contractions/detail/periodic_chi_stars.hpp>)
class AtomicBasis;
struct SymmetryContext;
using GdlaXStars = gdla::contractions::PeriodicPolarizability<double>::XStars;

// The same shell rotations apply to the C-G half-products of chi0 and GW.
// Return an empty plan on every rank if a local rotation cannot be built.
GdlaXStars gdla_x_stars(MPI_Comm comm, const SymmetryContext &ctx,
                        const AtomicBasis &abf, const AtomicBasis &ao,
                        const std::array<int, 3> &period, const std::vector<bool> &allowed = {});
#endif

// Earlier packages expose set_symmetry but reject active sectors.
template <typename Solver, typename = void>
inline constexpr bool gdla_output_sectors = false;

template <typename Solver>
inline constexpr bool gdla_output_sectors<Solver, std::void_t<decltype(Solver::supports_output_sectors)>> =
    Solver::supports_output_sectors;

// The dense Gamma layouts require unrestricted outputs. Select the
// image-resolved solver for crystal sectors even on a one-cell grid.
template <typename Solver, typename Basis>
void gdla_gw_layout(Solver &solver, const Basis &ao, const Basis &aux, bool sectors, bool atom_pairs)
{
    if constexpr (gdla_output_sectors<Solver>)
    {
        if (sectors)
        {
            solver.use_periodic_atom_pairs(ao, aux);
            return;
        }
    }
    if (atom_pairs)
        solver.use_atom_pairs(ao, aux);
    else
        solver.use_dense_blocks(ao, aux);
}

inline bool gdla_gamma_grid(const PeriodicBoundaryData &pbc)
{
    return pbc.period_array == std::array<int, 3>{1, 1, 1}
        && pbc.kfrac_list.size() == 1 && is_gamma_point(pbc.kfrac_list.front());
}

inline bool gdla_periodic_grid(const PeriodicBoundaryData &pbc)
{
    return pbc.get_n_cells_bvk() > 1;
}

inline const char *gdla_contraction_device(bool use_gpu)
{
#if defined(LIBRPA_USE_HIP)
    return use_gpu ? "HIP" : "CPU";
#elif defined(LIBRPA_USE_CUDA)
    return use_gpu ? "CUDA" : "CPU";
#else
    return use_gpu ? "GPU" : "CPU";
#endif
}

using GdlaChi0Dispatch = std::pair<std::string_view, std::string_view>;

template <typename Solver>
auto gdla_chi0_dispatch(const Solver &solver, int)
    -> decltype(solver.chi0_dispatch(), GdlaChi0Dispatch{})
{
    const auto dispatch = solver.chi0_dispatch();
    return {dispatch.layout, dispatch.transport};
}

// Older installed LibGDLA packages can still run the same contraction.
template <typename Solver>
GdlaChi0Dispatch gdla_chi0_dispatch(const Solver &, long)
{
    return {"unavailable", "unavailable"};
}

// Upper Gamma chi0 atom blocks, left on the rank that computed them. False if
// the package or the layout has no such result: call cal_chi0s() instead.
template <typename Solver>
auto gdla_chi0_local_upper(Solver &solver, int) -> decltype(solver.try_cal_chi0s_local_upper())
{
    return solver.try_cal_chi0s_local_upper();
}

template <typename Solver>
bool gdla_chi0_local_upper(Solver &, long)
{
    return false;
}

// Rank contributions of the row and column atoms of W in the superatom layout,
// empty if W has the ordinary atom-pair owners. Call after set_Cs.
template <typename Solver>
auto gdla_w_axes(const Solver &solver, int) -> decltype(solver.superatom_w_axes())
{
    return solver.superatom_w_axes();
}

template <typename Solver>
std::map<int, std::array<int, 2>> gdla_w_axes(const Solver &, long)
{
    return {};
}

// Set W blocks that are already on the owners given by gdla_w_axes.
template <typename Solver, typename Blocks>
auto gdla_set_local_w(Solver &solver, const Blocks &blocks, double threshold, int)
    -> decltype(solver.set_local_superatom_Ws(blocks, threshold))
{
    solver.set_local_superatom_Ws(blocks, threshold);
}

template <typename Solver, typename Blocks>
void gdla_set_local_w(Solver &solver, const Blocks &blocks, double threshold, long)
{
    solver.set_Ws(blocks, threshold);
}

// Query cached FarW rank, near atom-pair mask, and per-atom Q_I after the first superatom CWCG call.
template <typename Solver>
auto gdla_query_far_w(const Solver &solver, int &far_rank,
                      std::vector<std::pair<int, int>> &near_pairs,
                      std::map<int, std::vector<double>> &atom_Q, int)
    -> decltype(solver.superatom_far_w_query(far_rank, near_pairs, atom_Q))
{
    return solver.superatom_far_w_query(far_rank, near_pairs, atom_Q);
}

template <typename Solver>
bool gdla_query_far_w(const Solver &, int &, std::vector<std::pair<int, int>> &,
                      std::map<int, std::vector<double>> &, long)
{
    return false;
}

// Set split local W: near_blocks holds only near atom pairs, far_blocks holds Q^T W Q.
template <typename Solver, typename Blocks>
auto gdla_set_local_w_split(Solver &solver, const Blocks &near_blocks, const Blocks &far_blocks,
                            int far_rank, double threshold, int)
    -> decltype(solver.set_local_superatom_Ws_split(near_blocks, far_blocks, far_rank, threshold))
{
    solver.set_local_superatom_Ws_split(near_blocks, far_blocks, far_rank, threshold);
}

template <typename Solver, typename Blocks>
void gdla_set_local_w_split(Solver &solver, const Blocks &near_blocks, const Blocks &,
                            int, double threshold, long)
{
    solver.set_Ws(near_blocks, threshold);
}

// Check / transfer / adopt SuperAtomCache between Gamma chi0 and GW solvers.
template <typename Solver>
auto gdla_has_superatom_cache(const Solver &solver, int)
    -> decltype(solver.has_superatom_cache())
{
    return solver.has_superatom_cache();
}

template <typename Solver>
bool gdla_has_superatom_cache(const Solver &, long)
{
    return false;
}

template <typename Solver>
auto gdla_take_superatom_cache(Solver &solver, int)
    -> decltype(solver.take_superatom_cache(), std::shared_ptr<void>{})
{
    return std::shared_ptr<void>(solver.take_superatom_cache());
}

template <typename Solver>
std::shared_ptr<void> gdla_take_superatom_cache(Solver &, long)
{
    return {};
}

#if __has_include(<gdla/contractions/detail/AtomPair_Device.h>)
template <typename Solver>
auto gdla_adopt_superatom_cache(Solver &solver, std::shared_ptr<void> cache, int)
    -> decltype(solver.adopt_superatom_cache(
        std::static_pointer_cast<gdla::contractions::detail::Pair2D::SuperAtomCoefficients>(
            std::move(cache))))
{
    return solver.adopt_superatom_cache(
        std::static_pointer_cast<gdla::contractions::detail::Pair2D::SuperAtomCoefficients>(
            std::move(cache)));
}
#endif

template <typename Solver>
bool gdla_adopt_superatom_cache(Solver &, std::shared_ptr<void>, long)
{
    return false;
}

template <typename Solver>
auto gdla_superatom_c_adjacency(const Solver &solver, int natom,
                                std::vector<std::uint8_t> &adj, int)
    -> decltype(solver.superatom_c_adjacency(natom, adj))
{
    return solver.superatom_c_adjacency(natom, adj);
}

template <typename Solver>
bool gdla_superatom_c_adjacency(const Solver &, int, std::vector<std::uint8_t> &, long)
{
    return false;
}

#if __has_include(<gdla/contractions/detail/AtomPair_Device.h>)
template <typename Solver>
auto gdla_build_sparse_u(Solver &solver, const BlacsCtxtHandler &blacs_h,
                         const AbfTransform &sinvS, const Vector3_Order<double> &q,
                         const AtomicBasis &basis_large, double *out_density, int)
    -> decltype(solver.try_build_superatom_sparse_u(
        std::declval<const gdla::contractions::detail::Pair2D::SparseUInput &>(), out_density))
{
    if (!sinvS.has_sparse_real(q)) return false;
    const auto &tile = sinvS.sparse_real_tiles.at(q);
    gdla::contractions::detail::Pair2D::SparseUInput in;
    in.n_small = sinvS.desc.m();
    in.n_large = sinvS.desc.n();
    in.mb = sinvS.desc.mb();
    in.nb = sinvS.desc.nb();
    in.m_loc = tile.m_loc;
    in.n_loc = tile.n_loc;
    in.nprows = blacs_h.nprows;
    in.npcols = blacs_h.npcols;
    in.myprow = blacs_h.myprow;
    in.mypcol = blacs_h.mypcol;
    for (std::size_t a = 0; a < basis_large.n_atoms; ++a)
    {
        in.atom_large_range[static_cast<int>(a)] = {
            static_cast<int>(basis_large.get_part_range()[a]),
            static_cast<int>(basis_large[a])};
    }
    in.col_ptr = tile.col_ptr.data();
    in.row_idx = tile.row_idx.data();
    in.values = tile.values.data();
    return solver.try_build_superatom_sparse_u(in, out_density);
}
#endif

template <typename Solver>
bool gdla_build_sparse_u(Solver &, const BlacsCtxtHandler &, const AbfTransform &,
                         const Vector3_Order<double> &, const AtomicBasis &, double *, long)
{
    return false;
}

template <typename Solver>
auto gdla_release_sparse_u(Solver &solver, int)
    -> decltype(solver.release_superatom_sparse_u(), void())
{
    solver.release_superatom_sparse_u();
}

template <typename Solver>
void gdla_release_sparse_u(Solver &, long)
{
}

template <typename Solver>
auto gdla_chi0_shrink_blacs(Solver &solver, double factor, double *chi0_small_out, int lld_out, int)
    -> decltype(solver.try_cal_chi0s_shrink_blacs(factor, chi0_small_out, lld_out))
{
    return solver.try_cal_chi0s_shrink_blacs(factor, chi0_small_out, lld_out);
}

template <typename Solver>
bool gdla_chi0_shrink_blacs(Solver &, double, double *, int, long)
{
    return false;
}

template <typename Solver, typename Blocks>
auto gdla_set_local_w_far_only(Solver &solver, const Blocks &far_blocks,
                               int far_rank, double threshold, int)
    -> decltype(solver.set_local_superatom_Ws_far_only(far_blocks, far_rank, threshold))
{
    solver.set_local_superatom_Ws_far_only(far_blocks, far_rank, threshold);
}

template <typename Solver, typename Blocks>
void gdla_set_local_w_far_only(Solver &, const Blocks &, int, double, long)
{
}

template <typename Solver, typename Result>
auto gdla_try_paired_sigmas_from_small_w(Solver &solver, const double *w_small_ptr, int lld_s,
                                         bool w_small_on_device, bool symmetric_w,
                                         const std::array<std::string, 2> &signs, Result &result,
                                         const std::function<void()> &on_w_small_consumed, int)
    -> decltype(solver.try_cal_Sigmas_pair_from_small_w(w_small_ptr, lld_s, w_small_on_device,
                                                        symmetric_w, signs, result,
                                                        on_w_small_consumed))
{
    return solver.try_cal_Sigmas_pair_from_small_w(w_small_ptr, lld_s, w_small_on_device,
                                                   symmetric_w, signs, result, on_w_small_consumed);
}

template <typename Solver, typename Result>
bool gdla_try_paired_sigmas_from_small_w(Solver &, const double *, int, bool, bool,
                                         const std::array<std::string, 2> &, Result &,
                                         const std::function<void()> &, long)
{
    return false;
}

}  // namespace librpa_int
