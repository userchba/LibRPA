#include <array>
#include <cassert>
#include <iostream>
#include <map>
#include <utility>
#include <vector>

#include "../core/ri.h"
#include "../core/direct_2d_bridge.h"

using namespace librpa_int;

static void check_direct_bridge(const BlacsCtxtHandler &grid)
{
    // Distinct widths and split blocks expose transposed axes and stale offsets.
    const AtomicBasis basis(std::vector<std::size_t>{3, 5, 1, 2});
    const int offset[] = {0, 3, 8, 9, 11};
    ArrayDesc desc(grid);
    desc.init(11, 11, 2, 2, 0, 0);
    direct_2d::BlacsToGdlaWPlan extract;
    direct_2d::BlacsAtomScatterPlan scatter;
    scatter.init(grid, desc, basis);
    const int ld = desc.lld();
    const std::size_t size = ld * desc.n_loc();
    // Reinitialize to the default layout after using the superatom layout.
    for (bool local : {true, false})
    {
        extract.init(grid, desc, basis);
        if (local)
            for (int i = 0; i < 4; ++i)
                extract.w_axes[i] = {((i / 2 + 1) % grid.nprows) * grid.npcols, (i / 2) % grid.npcols};
        for (int step : {1, 2})
        {
            const auto value = [step](int i, int j) { return 1000 * step + 20 * i + j; };
            auto src = direct_2d::host_room<double>(size);
            for (int j = 0; j < desc.n_loc(); ++j)
                for (int i = 0; i < desc.m_loc(); ++i)
                    src[j * ld + i] = value(desc.indx_l2g_r(i), desc.indx_l2g_c(j));
            auto blocks = extract.extract_real_gamma(std::move(src), ld, grid.comm());
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b)
                {
                    const int owner = local ? ((a / 2 + 1) % grid.nprows) * grid.npcols + (b / 2) % grid.npcols
                                            : grid.get_pnum(a % grid.nprows, b % grid.npcols);
                    const auto key = std::make_pair(b, std::array<int, 3>{});
                    const bool here = blocks.count(a) && blocks.at(a).count(key);
                    assert(here == (owner == grid.myid));
                    if (!here) continue;
                    const auto &t = blocks.at(a).at(key);
                    for (int i = offset[a]; i < offset[a + 1]; ++i)
                        for (int j = offset[b]; j < offset[b + 1]; ++j)
                            assert(t.ptr()[(i - offset[a]) * basis[b] + j - offset[b]] == value(i, j));
                }
            const auto dst = scatter.scatter_gamma_upper_to_blacs<double, double>(std::move(blocks), 2.0, ld, grid.comm());
            assert(blocks.empty());
            for (int j = 0; j < desc.n_loc(); ++j)
                for (int i = 0; i < desc.m_loc(); ++i)
                {
                    const int r = desc.indx_l2g_r(i), c = desc.indx_l2g_c(j);
                    int a, b, k;
                    basis.get_local_index(r, a, k);
                    basis.get_local_index(c, b, k);
                    assert(dst[j * ld + i] == 2.0 * (a > b ? value(c, r) : value(r, c)));
                }
        }
    }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    {
        BlacsCtxtHandler grid(MPI_COMM_WORLD);
        grid.init();
        grid.set_square_grid();
        check_direct_bridge(grid);
        // A real chi0 comes back complex, and the last matrix removes the entry.
        const Vector3_Order<double> q{0, 0, 0};
        Matd chi(2, 3, MAJOR::COL);
        for (int k = 0; k < 6; ++k) chi.ptr()[k] = k - 2.5;
        std::map<double, std::map<Vector3_Order<double>, Matd>> real_blocks;
        real_blocks[0.5][q] = chi;
        direct_2d::store_blacs_chi0(nullptr, ArrayDesc(grid), {}, std::move(real_blocks));
        assert(direct_2d::has_blacs_chi0(nullptr, 0.5, q) && !direct_2d::has_blacs_chi0(nullptr, 1.0, q));
        const auto back = direct_2d::take_blacs_chi0(nullptr, 0.5, q);
        for (int k = 0; k < 6; ++k) assert(back.ptr()[k] == std::complex<double>(k - 2.5));
        assert(!direct_2d::has_blacs_chi0(nullptr, 0.5, q));
        if (grid.myid == 0) std::cout << "direct 2D bridge checks passed" << std::endl;
    }
    MPI_Finalize();
}
