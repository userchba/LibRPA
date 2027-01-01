#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <numeric>
#include <utility>
#include <vector>

#include "../core/abf_projection.h"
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

static void check_sym_packed_and_panels(const BlacsCtxtHandler &grid)
{
    const AtomicBasis basis(std::vector<std::size_t>{6, 8, 5, 7, 6, 8}); // n = 40
    const int n = as_int(basis.nb_total);
    const int m = 16;
    const Vector3_Order<double> q{0, 0, 0};

    DistributedAbfProjection proj(grid, n, m, false);
    const auto &ld_desc = proj.large();
    const auto &sd_desc = proj.small();
    const int block = ld_desc.nb();

    // 1. Test SymPackedLayout pack / axpy_from_full / unpack_full_host & sym chi0 registry
    direct_2d::SymPackedLayout sym_layout;
    sym_layout.init(sd_desc);
    const auto sym_val = [](int i, int j) {
        const int a = std::min(i, j), b = std::max(i, j);
        return 0.3 * a - 0.17 * b + 0.05 * (a * b % 13) + (i == j ? 2.0 : 0.0);
    };
    Matd full_s(sd_desc.m_loc(), sd_desc.n_loc(), MAJOR::COL);
    for (int j = 0; j < sd_desc.n_loc(); ++j)
        for (int i = 0; i < sd_desc.m_loc(); ++i)
            full_s(i, j) = sym_val(sd_desc.indx_l2g_r(i), sd_desc.indx_l2g_c(j));

    std::vector<double> packed(sym_layout.packed_size, 0.0);
    sym_layout.pack(full_s.ptr(), packed.data());
    sym_layout.axpy_from_full(0.5, full_s.ptr(), packed.data());
    const auto unpacked = sym_layout.unpack_full_host(packed.data(), sd_desc);
    for (int j = 0; j < sd_desc.n_loc(); ++j)
        for (int i = 0; i < sd_desc.m_loc(); ++i)
            assert(std::abs(unpacked(i, j) - 1.5 * full_s(i, j)) < 1e-13);

    {
        std::map<double, std::map<Vector3_Order<double>, std::vector<double>>> sym_map;
        sym_map[0.25][q] = packed;
        direct_2d::store_blacs_chi0_sym(nullptr, sd_desc, std::move(sym_map));
        assert(direct_2d::has_blacs_chi0(nullptr, 0.25, q));
        assert(direct_2d::has_blacs_chi0_sym(nullptr, 0.25, q));
        const auto real_back = direct_2d::take_blacs_chi0_real(nullptr, 0.25, q);
        for (std::size_t k = 0; k < full_s.size(); ++k)
            assert(std::abs(real_back.ptr()[k] - 1.5 * full_s.ptr()[k]) < 1e-13);
        assert(!direct_2d::has_blacs_chi0(nullptr, 0.25, q));
    }

    // 2. Test real_tiles AbfTransform + multi-panel shrink & unfold parity against apply_real_cached
    AbfTransform u_real(grid, m, n);
    Matd u_tile(u_real.desc.m_loc(), u_real.desc.n_loc(), MAJOR::COL);
    for (int j = 0; j < u_real.desc.n_loc(); ++j)
        for (int i = 0; i < u_real.desc.m_loc(); ++i)
            u_tile(i, j) = std::sin(0.7 * u_real.desc.indx_l2g_r(i) + 1.1 * u_real.desc.indx_l2g_c(j));
    u_real.real_tiles.emplace(q, std::move(u_tile));
    proj.set_U(u_real, q);
    assert(proj.u_is_real());

    // Build symmetric large matrix and atom-pair upper blocks
    const auto large_val = [](int i, int j) {
        const int a = std::min(i, j), b = std::max(i, j);
        return std::cos(0.3 * a + 0.2 * b) + (i == j ? 1.5 : 0.0);
    };
    const int ld_l = ld_desc.m_loc();
    auto large_full = direct_2d::host_room<double>(std::max<std::size_t>(1, std::size_t(ld_l) * ld_desc.n_loc()));
    for (int j = 0; j < ld_desc.n_loc(); ++j)
        for (int i = 0; i < ld_desc.m_loc(); ++i)
            large_full[std::size_t(j) * ld_l + i] = large_val(ld_desc.indx_l2g_r(i), ld_desc.indx_l2g_c(j));

    std::vector<double> ref_shrink(std::max<std::size_t>(1, std::size_t(sd_desc.m_loc()) * sd_desc.n_loc()));
    proj.apply_real_cached(large_full.get(), ref_shrink.data(), false);

    direct_2d::BlacsToGdlaWPlan extract_ref, extract_panel;
    extract_ref.init(grid, ld_desc, basis);
    extract_panel.init(grid, ld_desc, basis);
    auto large_copy = direct_2d::host_room<double>(std::max<std::size_t>(1, std::size_t(ld_l) * ld_desc.n_loc()));
    std::copy_n(large_full.get(), std::size_t(ld_l) * ld_desc.n_loc(), large_copy.get());
    auto blocks_orig = extract_ref.extract_real_gamma(std::move(large_copy), ld_l, grid.comm());

    direct_2d::BlacsAtomScatterPlan scatter;
    scatter.init(grid, ld_desc, basis);

    // Reference unfold from full_s
    auto ref_unfold = direct_2d::host_room<double>(std::max<std::size_t>(1, std::size_t(ld_l) * ld_desc.n_loc()));
    proj.apply_real_cached(full_s.ptr(), ref_unfold.get(), true);
    auto ref_unfold_blocks = extract_ref.extract_real_gamma(std::move(ref_unfold), ld_l, grid.comm());

    // Pack full_s for symmetric unfold
    std::vector<double> full_s_packed(sym_layout.packed_size, 0.0);
    sym_layout.pack(full_s.ptr(), full_s_packed.data());

    const int stride = block * std::lcm(std::max(1, ld_desc.nprows()), std::max(1, ld_desc.npcols()));
    const int max_p = std::max(1, (n + stride - 1) / stride);
    setenv("LIBRPA_SCATTER_CHUNK_MB", "0.001", 1);
    for (int req_p : {1, 2, 3, 4})
    {
        proj.set_panel_count(req_p);
        assert(static_cast<int>(proj.panels().size()) == std::min(req_p, max_p));
        auto blocks_copy = blocks_orig;
        const auto &panels = proj.panels();

        // Streamed panel scatter (multi-chunk) + shrink
        proj.begin_real_shrink();
        for (std::size_t p = 0; p < panels.size(); ++p)
        {
            const auto &cp = panels[p];
            auto pbuf = scatter.scatter_gamma_upper_to_blacs_panel<double, double>(
                blocks_copy, 1.0, cp.large_panel.m_loc(), cp.large_panel.n_loc(),
                cp.col_begin, cp.col_end, grid.comm(), (p + 1 == panels.size()) ? &blocks_copy : nullptr);
            proj.accumulate_real_shrink_panel(as_int(p), pbuf.get());
        }
        assert(blocks_copy.empty());
        std::vector<double> got_shrink(ref_shrink.size(), 0.0);
        proj.finish_real_shrink(got_shrink.data());
        for (std::size_t k = 0; k < std::size_t(sd_desc.m_loc()) * sd_desc.n_loc(); ++k)
            assert(std::abs(got_shrink[k] - ref_shrink[k]) < 1e-12);

        // Streamed panel symmetric unfold + extract (both full and upper-triangle symmetric)
        for (bool upper_only : {false, true})
        {
            auto upper = direct_2d::host_room<double>(std::max<std::size_t>(1, std::size_t(sd_desc.m_loc()) * sd_desc.n_loc()));
            sym_layout.unpack_upper_half_diag(full_s_packed.data(), upper.get());
            proj.begin_real_unfold_upper_half_diag(upper.get());
            std::vector<double *> pair_ptrs;
            const auto ranges = proj.panel_ranges();
            const auto row_ends = upper_only ? extract_panel.compute_panel_upper_row_ends(ranges)
                                             : std::vector<int>{};
            auto got_blocks = extract_panel.allocate_real_gamma_panels(ranges, grid.comm(), pair_ptrs, upper_only);
            for (std::size_t p = 0; p < panels.size(); ++p)
            {
                const auto &cp = panels[p];
                if (upper_only)
                {
                    const int r_end = row_ends[p];
                    const auto ud = proj.upper_unfold_desc(as_int(p), r_end);
                    const std::size_t np = std::size_t(ud.m_loc()) * ud.n_loc();
                    auto pbuf = direct_2d::host_room<double>(std::max<std::size_t>(1, np));
                    proj.compute_real_unfold_panel_upper(as_int(p), r_end, pbuf.get());
                    extract_panel.extract_real_gamma_panel(as_int(p), std::move(pbuf),
                                                           ud.m_loc(), pair_ptrs, grid.comm());
                }
                else
                {
                    const std::size_t np = std::size_t(cp.large_panel.m_loc()) * cp.large_panel.n_loc();
                    auto pbuf = direct_2d::host_room<double>(std::max<std::size_t>(1, np));
                    proj.compute_real_unfold_panel(as_int(p), pbuf.get());
                    extract_panel.extract_real_gamma_panel(as_int(p), std::move(pbuf),
                                                           cp.large_panel.m_loc(), pair_ptrs, grid.comm());
                }
            }
            proj.end_real_unfold();

            assert(got_blocks.size() == ref_unfold_blocks.size());
            for (const auto &[I, rights] : ref_unfold_blocks)
                for (const auto &[key, t_ref] : rights)
                {
                    const auto &t_got = got_blocks.at(I).at(key);
                    assert(t_got.get_shape_all() == t_ref.get_shape_all());
                    for (std::size_t k = 0; k < t_ref.get_shape_all(); ++k)
                        assert(std::abs(t_got.ptr()[k] - t_ref.ptr()[k]) < 1e-12);
                }
        }

        // B-2 active-pair mask: extract only symmetric active subset and verify exact values & omission
        {
            const int na = as_int(basis.n_atoms);
            std::vector<std::uint8_t> mask(std::size_t(na) * na, 0);
            for (int I = 0; I < na; ++I)
                for (int J = 0; J < na; ++J)
                    if (std::abs(I - J) <= 1) mask[std::size_t(I) * na + J] = 1;
            extract_panel.set_active_pairs(mask);
            for (bool upper_only : {false, true})
            {
                auto upper = direct_2d::host_room<double>(std::max<std::size_t>(1, std::size_t(sd_desc.m_loc()) * sd_desc.n_loc()));
                sym_layout.unpack_upper_half_diag(full_s_packed.data(), upper.get());
                proj.begin_real_unfold_upper_half_diag(upper.get());
                std::vector<double *> pair_ptrs;
                const auto ranges = proj.panel_ranges();
                const auto row_ends = upper_only ? extract_panel.compute_panel_upper_row_ends(ranges)
                                                 : std::vector<int>{};
                auto got_blocks = extract_panel.allocate_real_gamma_panels(ranges, grid.comm(), pair_ptrs, upper_only);
                for (std::size_t p = 0; p < panels.size(); ++p)
                {
                    const auto &cp = panels[p];
                    if (upper_only)
                    {
                        const int r_end = row_ends[p];
                        const auto ud = proj.upper_unfold_desc(as_int(p), r_end);
                        const std::size_t np = std::size_t(ud.m_loc()) * ud.n_loc();
                        auto pbuf = direct_2d::host_room<double>(std::max<std::size_t>(1, np));
                        proj.compute_real_unfold_panel_upper(as_int(p), r_end, pbuf.get());
                        extract_panel.extract_real_gamma_panel(as_int(p), std::move(pbuf),
                                                               ud.m_loc(), pair_ptrs, grid.comm());
                    }
                    else
                    {
                        const std::size_t np = std::size_t(cp.large_panel.m_loc()) * cp.large_panel.n_loc();
                        auto pbuf = direct_2d::host_room<double>(std::max<std::size_t>(1, np));
                        proj.compute_real_unfold_panel(as_int(p), pbuf.get());
                        extract_panel.extract_real_gamma_panel(as_int(p), std::move(pbuf),
                                                               cp.large_panel.m_loc(), pair_ptrs, grid.comm());
                    }
                }
                proj.end_real_unfold();

                for (const auto &[I, rights] : ref_unfold_blocks)
                    for (const auto &[key, t_ref] : rights)
                    {
                        const int J = key.first;
                        const bool present = got_blocks.count(I) && got_blocks.at(I).count(key);
                        assert(present == (mask[std::size_t(I) * na + J] != 0));
                        if (!present) continue;
                        const auto &t_got = got_blocks.at(I).at(key);
                        assert(t_got.get_shape_all() == t_ref.get_shape_all());
                        for (std::size_t k = 0; k < t_ref.get_shape_all(); ++k)
                            assert(std::abs(t_got.ptr()[k] - t_ref.ptr()[k]) < 1e-12);
                    }
            }
            extract_panel.set_active_pairs({});
        }

        // A2 sparse real U parity: build SparseRealTile from dense U and verify shrink & unfold
        {
            AbfTransform u_sparse(grid, m, n);
            AbfTransform::SparseRealTile sp;
            sp.m_loc = u_sparse.desc.m_loc();
            sp.n_loc = u_sparse.desc.n_loc();
            sp.col_ptr.resize(static_cast<std::size_t>(sp.n_loc) + 1, 0);
            const Matd dense_u = u_real.on_real(u_sparse.desc, q);
            for (int lc = 0; lc < sp.n_loc; ++lc)
            {
                for (int lr = 0; lr < sp.m_loc; ++lr)
                {
                    const double v = dense_u(lr, lc);
                    if (v != 0.0)
                    {
                        sp.row_idx.push_back(lr);
                        sp.values.push_back(v);
                    }
                }
                sp.col_ptr[static_cast<std::size_t>(lc) + 1] = sp.values.size();
            }
            u_sparse.sparse_real_tiles.emplace(q, std::move(sp));

            DistributedAbfProjection proj_sp(grid, n, m, false);
            proj_sp.set_panel_count(req_p);
            proj_sp.set_U(u_sparse, q);
            assert(proj_sp.u_is_real() && proj_sp.u_is_sparse());

            // Sparse shrink parity vs dense ref
            auto blocks_sp = blocks_orig;
            const auto &sp_panels = proj_sp.panels();
            proj_sp.begin_real_shrink();
            for (std::size_t p = 0; p < sp_panels.size(); ++p)
            {
                const auto &cp = sp_panels[p];
                auto pbuf = scatter.scatter_gamma_upper_to_blacs_panel<double, double>(
                    blocks_sp, 1.0, cp.large_panel.m_loc(), cp.large_panel.n_loc(),
                    cp.col_begin, cp.col_end, grid.comm(),
                    (p + 1 == sp_panels.size()) ? &blocks_sp : nullptr);
                proj_sp.accumulate_real_shrink_panel(as_int(p), pbuf.get());
            }
            assert(blocks_sp.empty());
            std::vector<double> sp_small(ref_shrink.size(), 0.0);
            proj_sp.finish_real_shrink(sp_small.data());
            for (std::size_t k = 0; k < std::size_t(sd_desc.m_loc()) * sd_desc.n_loc(); ++k)
                assert(std::abs(sp_small[k] - ref_shrink[k]) < 1e-12);

            // Sparse unfold parity (full & upper_only) vs dense ref
            for (bool upper_only : {false, true})
            {
                auto upper = direct_2d::host_room<double>(std::max<std::size_t>(1, std::size_t(sd_desc.m_loc()) * sd_desc.n_loc()));
                sym_layout.unpack_upper_half_diag(full_s_packed.data(), upper.get());
                proj_sp.begin_real_unfold_upper_half_diag(upper.get());
                std::vector<double *> pair_ptrs;
                const auto ranges = proj_sp.panel_ranges();
                const auto row_ends = upper_only ? extract_panel.compute_panel_upper_row_ends(ranges)
                                                 : std::vector<int>{};
                auto got_blocks = extract_panel.allocate_real_gamma_panels(ranges, grid.comm(), pair_ptrs, upper_only);
                for (std::size_t p = 0; p < sp_panels.size(); ++p)
                {
                    const auto &cp = sp_panels[p];
                    if (upper_only)
                    {
                        const int r_end = row_ends[p];
                        const auto ud = proj_sp.upper_unfold_desc(as_int(p), r_end);
                        const std::size_t np = std::size_t(ud.m_loc()) * ud.n_loc();
                        auto pbuf = direct_2d::host_room<double>(std::max<std::size_t>(1, np));
                        proj_sp.compute_real_unfold_panel_upper(as_int(p), r_end, pbuf.get());
                        extract_panel.extract_real_gamma_panel(as_int(p), std::move(pbuf),
                                                               ud.m_loc(), pair_ptrs, grid.comm());
                    }
                    else
                    {
                        const std::size_t np = std::size_t(cp.large_panel.m_loc()) * cp.large_panel.n_loc();
                        auto pbuf = direct_2d::host_room<double>(std::max<std::size_t>(1, np));
                        proj_sp.compute_real_unfold_panel(as_int(p), pbuf.get());
                        extract_panel.extract_real_gamma_panel(as_int(p), std::move(pbuf),
                                                               cp.large_panel.m_loc(), pair_ptrs, grid.comm());
                    }
                }
                proj_sp.end_real_unfold();
                assert(got_blocks.size() == ref_unfold_blocks.size());
                for (const auto &[I, rights] : ref_unfold_blocks)
                    for (const auto &[key, t_ref] : rights)
                    {
                        const auto &t_got = got_blocks.at(I).at(key);
                        assert(t_got.get_shape_all() == t_ref.get_shape_all());
                        for (std::size_t k = 0; k < t_ref.get_shape_all(); ++k)
                            assert(std::abs(t_got.ptr()[k] - t_ref.ptr()[k]) < 1e-12);
                    }
            }
        }
    }
    unsetenv("LIBRPA_SCATTER_CHUNK_MB");
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    {
        BlacsCtxtHandler grid(MPI_COMM_WORLD);
        grid.init();
        grid.set_square_grid();
        check_direct_bridge(grid);
        check_sym_packed_and_panels(grid);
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
        // Lazy per-frequency streaming provider
        int stream_calls = 0;
        direct_2d::store_blacs_chi0_stream(
            nullptr, ArrayDesc(grid), {0.25, 1.5}, q,
            [&](double f, const Vector3_Order<double> &) -> Matd {
                ++stream_calls;
                Matd m(2, 2, MAJOR::COL);
                for (int k = 0; k < 4; ++k) m.ptr()[k] = f * (k + 1);
                return m;
            });
        assert(direct_2d::has_blacs_chi0(nullptr, 0.25, q) && !direct_2d::has_blacs_chi0_sym(nullptr, 0.25, q));
        const auto s0 = direct_2d::take_blacs_chi0_real(nullptr, 0.25, q);
        assert(stream_calls == 1 && s0.ptr()[3] == 1.0 && !direct_2d::has_blacs_chi0(nullptr, 0.25, q));
        const auto s1 = direct_2d::take_blacs_chi0(nullptr, 1.5, q);
        assert(stream_calls == 2 && s1.ptr()[1] == std::complex<double>(3.0) &&
               !direct_2d::has_blacs_chi0(nullptr, 1.5, q));
        if (grid.myid == 0) std::cout << "direct 2D bridge checks passed" << std::endl;
    }
    MPI_Finalize();
}
