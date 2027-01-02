#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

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

}  // namespace librpa_int
