#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

#include "../core/abf_projection.h"
#include "../utils/constants.h"
#include "distributed_transform.h"

using namespace librpa_int;

namespace
{
using Q = Vector3_Order<double>;

ComplexMatrix sample(const int m, const int n, const double imag)
{
    ComplexMatrix u(m, n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            u(i, j) = {std::sin(1.3 * i + 0.7 * j), imag * std::cos(0.4 * i - j)};
    return u;
}

void check_tile(const Matz &tile, const ArrayDesc &desc, const ComplexMatrix &expected,
                const double threshold = 0.0)
{
    assert(tile.nr() == desc.m_loc() && tile.nc() == desc.n_loc() && tile.is_col_major());
    for (int i = 0; i < tile.nr(); ++i)
        for (int j = 0; j < tile.nc(); ++j)
            assert(std::abs(tile(i, j) - expected(desc.indx_l2g_r(i), desc.indx_l2g_c(j))) <=
                   threshold);
}

// Every group of ranks gets the complete matrix in the layout of its own grid.
void test_other_grids(const BlacsCtxtHandler &world, const int n_groups)
{
    const int m = 7, n = 12;
    const Q q1{0, 0, 0}, q2{0.5, 0, 0};
    const std::map<Q, ComplexMatrix> matrices{{q1, sample(m, n, 0.0)}, {q2, sample(m, n, 0.3)}};
    const auto u = distribute_transform(world, matrices);
    // The same grid needs no second copy.
    const Matz shared = u.on(AbfTransform(world, m, n).desc, q2);
    assert(shared.sptr() == u.tiles.at(q2).sptr());

    MPI_Comm part;
    MPI_Comm_split(world.comm(), world.myid * n_groups / world.nprocs, world.myid, &part);
    {
        BlacsCtxtHandler grid(part);
        grid.init();
        grid.set_square_grid();
        const auto desc = AbfTransform(grid, m, n).desc;
        for (const auto &[q, matrix] : matrices) check_tile(u.on(desc, q), desc, matrix);

        // (U X) U^dagger with X = 1 on the grid of the group
        DistributedAbfProjection projection(grid, n, m, false);
        for (const auto &[q, matrix] : matrices)
        {
            const auto &large = projection.large(), &small = projection.small();
            Matz x(large.m_loc(), large.n_loc(), MAJOR::COL), y(small.m_loc(), small.n_loc(),
                                                                MAJOR::COL);
            x.zero_out();
            for (int i = 0; i < x.nr(); ++i)
                for (int j = 0; j < x.nc(); ++j)
                    if (large.indx_l2g_r(i) == large.indx_l2g_c(j)) x(i, j) = 1.0;
            projection.set_U(u, q);
            assert(projection.u_is_real() == (q == q1));
            projection.apply(u, q, x.ptr(), y.ptr(), false);
            check_tile(y, small, matrix * transpose(matrix, true), 1e-13);
        }
        grid.exit();
    }
    MPI_Comm_free(&part);

    bool rejected = false;
    try
    {
        u.on(AbfTransform(world, n, m).desc, q1);
    }
    catch (const std::invalid_argument &)
    {
        rejected = true;
    }
    assert(rejected);
}

void test_rectangular_auxiliary_q_restore_with_reciprocal_gauge(const BlacsCtxtHandler &grid)
{
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1, 0, 0, 0, 1, 0, 0, 0, 1});
    pbc.set_kgrids_kvec(3, 1, 1, {0, 0, 0, TWO_PI / 3, 0, 0, 2 * TWO_PI / 3, 0, 0});
    SymmetryContext context;
    context.set_crystal_structure(pbc.latvec, pbc.G, {{0, 0}, {1, 1}},
                                  {{0, {0.17, 0, 0}}, {1, {0.41, 0, 0}}});
    context.set_rspace_operations({SpaceGroupSymOp::IDENTITY});
    context.set_symmetry_spin_operations({SymmetrySpinOperation{}}, true);
    context.build_periodic_mappings(pbc, pbc.Rlist);
    context.build_rsh_rotations(
        {-1, 1, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M, LIBRPA_RSH_COEFF_1_M}, 0);
    context.build_kstar_member_rotations(0);
    context.set_available();
    const auto view = build_symmetry_qpoint_view(context, pbc, true);
    assert(view.representatives.size() == 2);
    AtomicBasis left(std::vector<std::size_t>{1, 1});
    AtomicBasis right(std::vector<std::size_t>{2, 1});
    left.set_l_shells({{0}, {0}});
    right.set_l_shells({{0, 0}, {0}});
    ComplexMatrix gamma(2, 3), source(2, 3);
    for (int i = 0; i < gamma.size; ++i)
    {
        gamma.c[i] = 0.2 + 0.03 * i;
        source.c[i] = {0.3 + 0.05 * i, 0.07 * (i + 1)};
    }
    std::map<Q, ComplexMatrix> input{{pbc.klist[0], gamma}, {pbc.klist[1], source}};
    const auto restore = [&]
    {
        return restore_symmetry_rectangular_q_map(distribute_transform(grid, input), pbc, view,
                                                  context, left, right);
    };
    const auto full = restore();
    assert(full.tiles.size() == 3);
    check_tile(full.tiles.at(pbc.klist[0]), full.desc, gamma);
    check_tile(full.tiles.at(pbc.klist[1]), full.desc, source);
    ComplexMatrix expected(2, 3);
    const std::array<double, 2> left_position{0.17, 0.41};
    const std::array<double, 3> right_position{0.17, 0.17, 0.41};
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j)
            expected(i, j) = std::polar(1.0, TWO_PI * (left_position[i] - right_position[j])) *
                             std::conj(source(i, j));
    check_tile(full.tiles.at(pbc.klist[2]), full.desc, expected, 1e-12);
    // A given q point is kept bit by bit.
    input.emplace(pbc.klist[2], expected);
    check_tile(restore().tiles.at(pbc.klist[2]), full.desc, expected);
    // Only one rank holds the wrong element, but every rank must reject it.
    input.at(pbc.klist[2])(1, 0) += 0.01;
    bool rejected = false;
    try
    {
        restore();
    }
    catch (const std::runtime_error &)
    {
        rejected = true;
    }
    assert(rejected);
}
}  // namespace

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    {
        BlacsCtxtHandler world(MPI_COMM_WORLD);
        world.init();
        world.set_square_grid();
        test_other_grids(world, 1);
        test_other_grids(world, world.nprocs > 1 ? 2 : 1);
        test_other_grids(world, world.nprocs);
        test_rectangular_auxiliary_q_restore_with_reciprocal_gauge(world);
        if (world.myid == 0) std::cout << "test_abf_transform passed\n";
    }
    MPI_Finalize();
    return 0;
}
