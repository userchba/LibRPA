#pragma once

#include <mpi.h>
#include <algorithm>
#include <array>
#include <complex>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <valarray>
#include <vector>

#include "../math/matrix_m.h"
#include "../math/vector3_order.h"
#include "../mpi/base_blacs.h"
#include "../mpi/base_mpi.h"
#include "atomic_basis.h"
#include "abf_pack.h"

#ifdef LIBRPA_USE_LIBRI
#include <RI/global/Tensor.h>
#endif

namespace librpa_int
{
class Chi0;

namespace direct_2d
{
struct BlacsChi0Entry
{
    ArrayDesc desc;
    std::map<double, std::map<Vector3_Order<double>, Matz>> blocks;
};

inline std::map<const Chi0 *, BlacsChi0Entry> &blacs_chi0_registry()
{
    static std::map<const Chi0 *, BlacsChi0Entry> reg;
    return reg;
}

inline void store_blacs_chi0(const Chi0 *key, const ArrayDesc &desc,
                             std::map<double, std::map<Vector3_Order<double>, Matz>> &&blocks)
{
    auto &entry = blacs_chi0_registry()[key];
    entry.desc = desc;
    entry.blocks = std::move(blocks);
}

inline bool has_blacs_chi0(const Chi0 *key, double freq, const Vector3_Order<double> &q)
{
    const auto &reg = blacs_chi0_registry();
    auto it = reg.find(key);
    if (it == reg.end()) return false;
    auto fit = it->second.blocks.find(freq);
    if (fit == it->second.blocks.end()) return false;
    return fit->second.count(q) > 0;
}

inline const ArrayDesc &get_blacs_chi0_desc(const Chi0 *key)
{
    return blacs_chi0_registry().at(key).desc;
}

inline Matz take_blacs_chi0(const Chi0 *key, double freq, const Vector3_Order<double> &q)
{
    auto &reg = blacs_chi0_registry();
    auto &entry = reg.at(key);
    auto fit = entry.blocks.find(freq);
    auto qit = fit->second.find(q);
    Matz out = std::move(qit->second);
    fit->second.erase(qit);
    if (fit->second.empty()) entry.blocks.erase(fit);
    if (entry.blocks.empty()) reg.erase(key);
    return out;
}

inline void clear_blacs_chi0(const Chi0 *key)
{
    blacs_chi0_registry().erase(key);
}

// Precomputed mapping from global atom indices to 2D BLACS (pr, pc) sub-runs.
struct BlacsAtomScatterPlan
{
    struct Run { int offset, local, length; };
    int nprows = 0, npcols = 0, nprocs = 0, myid = 0;
    int m_loc = 0, n_loc = 0;
    std::vector<int> pnum; // pnum[pr * npcols + pc] -> MPI rank
    // row_runs[atom][pr] = list of contiguous runs of atom owned by row rank pr
    std::vector<std::vector<std::vector<Run>>> row_runs;
    std::vector<std::vector<std::vector<Run>>> col_runs;

    void init(const BlacsCtxtHandler &blacs_h, const ArrayDesc &desc, const AtomicBasis &basis)
    {
        nprows = blacs_h.nprows;
        npcols = blacs_h.npcols;
        nprocs = blacs_h.nprocs;
        myid = blacs_h.myid;
        m_loc = desc.m_loc();
        n_loc = desc.n_loc();
        pnum.resize(nprows * npcols);
        for (int pr = 0; pr < nprows; ++pr)
            for (int pc = 0; pc < npcols; ++pc)
                pnum[pr * npcols + pc] = blacs_h.get_pnum(pr, pc);

        const int natom = as_int(basis.n_atoms);
        const int mb = desc.mb(), nb = desc.nb();
        const int irsrc = desc.irsrc(), icsrc = desc.icsrc();
        row_runs.assign(natom, std::vector<std::vector<Run>>(nprows));
        col_runs.assign(natom, std::vector<std::vector<Run>>(npcols));

        for (int g = 0; g < as_int(basis.nb_total); ++g)
        {
            int atom = 0, off = 0;
            basis.get_local_index(g, atom, off);
            const int br = g / mb;
            const int pr = (irsrc + br) % nprows;
            const int lrow = (br / nprows) * mb + (g % mb);
            auto &vr = row_runs[atom][pr];
            if (vr.empty() || off != vr.back().offset + vr.back().length ||
                lrow != vr.back().local + vr.back().length)
                vr.push_back({off, lrow, 1});
            else
                ++vr.back().length;

            const int bc = g / nb;
            const int pc = (icsrc + bc) % npcols;
            const int lcol = (bc / npcols) * nb + (g % nb);
            auto &vc = col_runs[atom][pc];
            if (vc.empty() || off != vc.back().offset + vc.back().length ||
                lcol != vc.back().local + vc.back().length)
                vc.push_back({off, lcol, 1});
            else
                ++vc.back().length;
        }
    }

    template <typename Tdata, typename Tblacs, typename LocalChi0Map>
    void scatter_gamma_upper_to_blacs(const LocalChi0Map &local_chi0s,
                                      double factor,
                                      Tblacs *blacs_out,
                                      int ld_out,
                                      MPI_Comm comm) const
    {
        struct TileHdr { int lrow, lcol, rlen, clen; };
        struct PackTask
        {
            const Tdata *src;
            int stride;
            int r_off, c_off, r_len, c_len;
            int dst;
            bool reflect;
            std::size_t val_off;
        };

        std::vector<std::vector<TileHdr>> send_hdrs(nprocs);
        std::vector<std::size_t> rank_v_cnt(nprocs, 0);
        std::vector<PackTask> tasks;
        tasks.reserve(16384);

        // Pass 1: collect metadata and exact per-rank value counts (no data copy)
        for (const auto &[I, rights] : local_chi0s)
        {
            for (const auto &[JR, tensor] : rights)
            {
                const int J = JR.first;
                if (I > J) continue;
                if (tensor.shape.size() != 2 || !tensor.data || tensor.data->size() == 0) continue;
                const int stride = static_cast<int>(tensor.shape[1]);
                const Tdata *src = tensor.ptr();

                // Upper block: row=I, col=J -> src[r, c]
                for (int pr = 0; pr < nprows; ++pr)
                {
                    const auto &rrs = row_runs[I][pr];
                    if (rrs.empty()) continue;
                    for (int pc = 0; pc < npcols; ++pc)
                    {
                        const auto &crs = col_runs[J][pc];
                        if (crs.empty()) continue;
                        const int dst = pnum[pr * npcols + pc];
                        auto &hdrs = send_hdrs[dst];
                        for (const auto &cr : crs)
                            for (const auto &rr : rrs)
                            {
                                hdrs.push_back({rr.local, cr.local, rr.length, cr.length});
                                tasks.push_back({src, stride, rr.offset, cr.offset, rr.length, cr.length,
                                                 dst, false, rank_v_cnt[dst]});
                                rank_v_cnt[dst] += std::size_t(rr.length) * cr.length;
                            }
                    }
                }

                // Reflected lower block for I < J: row=J, col=I -> conj(src[c, r])
                if (I < J)
                {
                    for (int pr = 0; pr < nprows; ++pr)
                    {
                        const auto &rrs = row_runs[J][pr];
                        if (rrs.empty()) continue;
                        for (int pc = 0; pc < npcols; ++pc)
                        {
                            const auto &crs = col_runs[I][pc];
                            if (crs.empty()) continue;
                            const int dst = pnum[pr * npcols + pc];
                            auto &hdrs = send_hdrs[dst];
                            for (const auto &cr : crs)
                                for (const auto &rr : rrs)
                                {
                                    hdrs.push_back({rr.local, cr.local, rr.length, cr.length});
                                    tasks.push_back({src, stride, rr.offset, cr.offset, rr.length, cr.length,
                                                     dst, true, rank_v_cnt[dst]});
                                    rank_v_cnt[dst] += std::size_t(rr.length) * cr.length;
                                }
                        }
                    }
                }
            }
        }

        std::vector<int> sc_h(nprocs), rc_h(nprocs), sd_h(nprocs), rd_h(nprocs);
        std::vector<int> sc_v(nprocs), rc_v(nprocs), sd_v(nprocs), rd_v(nprocs);
        std::size_t tot_sh = 0, tot_sv = 0;
        for (int p = 0; p < nprocs; ++p)
        {
            sc_h[p] = static_cast<int>(send_hdrs[p].size() * 4);
            sc_v[p] = static_cast<int>(rank_v_cnt[p]);
            sd_h[p] = static_cast<int>(tot_sh);
            sd_v[p] = static_cast<int>(tot_sv);
            tot_sh += sc_h[p];
            tot_sv += sc_v[p];
        }
        MPI_Alltoall(sc_h.data(), 1, MPI_INT, rc_h.data(), 1, MPI_INT, comm);
        MPI_Alltoall(sc_v.data(), 1, MPI_INT, rc_v.data(), 1, MPI_INT, comm);
        std::size_t tot_rh = 0, tot_rv = 0;
        for (int p = 0; p < nprocs; ++p)
        {
            rd_h[p] = static_cast<int>(tot_rh);
            rd_v[p] = static_cast<int>(tot_rv);
            tot_rh += rc_h[p];
            tot_rv += rc_v[p];
        }

        std::vector<int> flat_sh(tot_sh), flat_rh(tot_rh);
        for (int p = 0; p < nprocs; ++p)
        {
            int *dst = flat_sh.data() + sd_h[p];
            for (const auto &h : send_hdrs[p])
            {
                *dst++ = h.lrow; *dst++ = h.lcol; *dst++ = h.rlen; *dst++ = h.clen;
            }
            send_hdrs[p].clear();
            send_hdrs[p].shrink_to_fit();
        }
        MPI_Alltoallv(flat_sh.data(), sc_h.data(), sd_h.data(), MPI_INT,
                      flat_rh.data(), rc_h.data(), rd_h.data(), MPI_INT, comm);
        flat_sh.clear(); flat_sh.shrink_to_fit();

        // Pass 2: OpenMP-parallel direct pack into single flat_sv buffer (zero duplicate copy)
        std::vector<Tblacs> flat_sv(tot_sv);
        auto conv = [factor](const Tdata &v, bool do_conj) -> Tblacs {
            if constexpr (std::is_same_v<Tdata, double>)
            {
                (void)do_conj;
                if constexpr (std::is_same_v<Tblacs, double>)
                    return factor * v;
                else
                    return Tblacs(factor * v, 0.0);
            }
            else
            {
                const auto val = do_conj ? std::conj(v) : v;
                if constexpr (std::is_same_v<Tblacs, double>)
                    return factor * val.real();
                else
                    return factor * val;
            }
        };

        const std::size_t n_tasks = tasks.size();
#pragma omp parallel for schedule(static) if(n_tasks >= 64)
        for (std::size_t t = 0; t < n_tasks; ++t)
        {
            const auto &tk = tasks[t];
            Tblacs *dst_p = flat_sv.data() + sd_v[tk.dst] + tk.val_off;
            if (!tk.reflect)
            {
                // Store col-major (r_len x c_len) for fast contiguous copy on receiver
                for (int j = 0; j < tk.c_len; ++j)
                {
                    const int c_idx = tk.c_off + j;
                    Tblacs *col_p = dst_p + std::size_t(j) * tk.r_len;
                    for (int i = 0; i < tk.r_len; ++i)
                        col_p[i] = conv(tk.src[std::size_t(tk.r_off + i) * tk.stride + c_idx], false);
                }
            }
            else
            {
                for (int j = 0; j < tk.c_len; ++j)
                {
                    const Tdata *row_src = tk.src + std::size_t(tk.c_off + j) * tk.stride + tk.r_off;
                    Tblacs *col_p = dst_p + std::size_t(j) * tk.r_len;
                    for (int i = 0; i < tk.r_len; ++i)
                        col_p[i] = conv(row_src[i], true);
                }
            }
        }
        tasks.clear(); tasks.shrink_to_fit();

        std::vector<Tblacs> flat_rv(tot_rv);
        MPI_Datatype vtype = std::is_same_v<Tblacs, double> ? MPI_DOUBLE : MPI_CXX_DOUBLE_COMPLEX;
        MPI_Alltoallv(flat_sv.data(), sc_v.data(), sd_v.data(), vtype,
                      flat_rv.data(), rc_v.data(), rd_v.data(), vtype, comm);
        flat_sv.clear(); flat_sv.shrink_to_fit();

        // Zero output and scatter received tiles in parallel
        const std::size_t total_out = std::size_t(ld_out) * n_loc;
#pragma omp parallel for schedule(static) if(total_out >= 65536)
        for (std::size_t k = 0; k < total_out; ++k) blacs_out[k] = Tblacs{};

        const std::size_t n_tiles = tot_rh / 4;
        std::vector<std::size_t> tile_val_off(n_tiles);
        std::size_t off = 0;
        for (std::size_t t = 0; t < n_tiles; ++t)
        {
            tile_val_off[t] = off;
            off += std::size_t(flat_rh[4 * t + 2]) * flat_rh[4 * t + 3];
        }
#pragma omp parallel for schedule(static) if(n_tiles >= 64)
        for (std::size_t t = 0; t < n_tiles; ++t)
        {
            const int lrow = flat_rh[4 * t + 0];
            const int lcol = flat_rh[4 * t + 1];
            const int rlen = flat_rh[4 * t + 2];
            const int clen = flat_rh[4 * t + 3];
            const Tblacs *src = flat_rv.data() + tile_val_off[t];
            for (int j = 0; j < clen; ++j)
                std::copy_n(src + std::size_t(j) * rlen, rlen,
                            blacs_out + std::size_t(lcol + j) * ld_out + lrow);
        }
    }
};

#ifdef LIBRPA_USE_LIBRI
// Precomputed direct extraction from 2D BLACS unfolded Wc to per-rank LibGDLA RI::Tensor<double>
// for a single tau point at a time (eliminating comm_map2_first and 16x RAM duplication).
// Communication schedule and tile headers are precomputed once and reused across all tau points;
// sender copies column-major sequentially with OpenMP (zero cache-miss stride) and receiver
// transposes L1-resident tiles into row-major RI::Tensor<double> with OpenMP.
struct BlacsToGdlaWPlan
{
    struct SendTile
    {
        int lrow, lcol, r_len, c_len;
        std::size_t val_off;
    };
    struct RecvTile
    {
        int I, J, r_off, c_off, r_len, c_len;
        std::size_t val_off;
    };

    int nprows = 0, npcols = 0, nprocs = 0, myid = 0, natom = 0;
    std::vector<int> pnum;
    std::vector<AbfRun> local_row_runs, local_col_runs;
    std::vector<int> atom_nb;

    mutable bool plan_ready = false;
    mutable std::vector<SendTile> send_tiles;
    mutable std::vector<RecvTile> recv_tiles;
    mutable std::vector<std::pair<int, int>> owned_pairs;
    mutable std::vector<int> sc_v, rc_v, sd_v, rd_v;
    mutable std::size_t tot_sv = 0, tot_rv = 0;

    void init(const BlacsCtxtHandler &blacs_h, const ArrayDesc &desc, const AtomicBasis &basis)
    {
        nprows = blacs_h.nprows;
        npcols = blacs_h.npcols;
        nprocs = blacs_h.nprocs;
        myid = blacs_h.myid;
        natom = as_int(basis.n_atoms);
        pnum.resize(nprows * npcols);
        for (int pr = 0; pr < nprows; ++pr)
            for (int pc = 0; pc < npcols; ++pc)
                pnum[pr * npcols + pc] = blacs_h.get_pnum(pr, pc);
        atom_nb.resize(natom);
        for (int a = 0; a < natom; ++a) atom_nb[a] = as_int(basis[a]);
        local_row_runs = abf_runs(desc.m_loc(), basis, [&](int i) { return desc.indx_l2g_r(i); });
        local_col_runs = abf_runs(desc.n_loc(), basis, [&](int j) { return desc.indx_l2g_c(j); });
        plan_ready = false;
    }

    int owner(int I, int J) const
    {
        return pnum[(I % nprows) * npcols + (J % npcols)];
    }

    void ensure_plan(MPI_Comm comm) const
    {
        if (plan_ready) return;

        struct TileHdr { int I, J, r_off, c_off, r_len, c_len; };
        std::vector<std::vector<TileHdr>> send_hdrs(nprocs);
        std::vector<std::vector<SendTile>> per_rank_send(nprocs);
        std::vector<std::size_t> rank_v_cnt(nprocs, 0);

        for (const auto &cr : local_col_runs)
            for (const auto &rr : local_row_runs)
            {
                const int dst = owner(rr.atom, cr.atom);
                send_hdrs[dst].push_back({rr.atom, cr.atom, rr.offset, cr.offset, rr.length, cr.length});
                per_rank_send[dst].push_back({rr.local, cr.local, rr.length, cr.length, rank_v_cnt[dst]});
                rank_v_cnt[dst] += std::size_t(rr.length) * cr.length;
            }

        std::vector<int> sc_h(nprocs), rc_h(nprocs), sd_h(nprocs), rd_h(nprocs);
        sc_v.assign(nprocs, 0);
        rc_v.assign(nprocs, 0);
        sd_v.assign(nprocs, 0);
        rd_v.assign(nprocs, 0);
        std::size_t tot_sh = 0;
        tot_sv = 0;
        for (int p = 0; p < nprocs; ++p)
        {
            sc_h[p] = static_cast<int>(send_hdrs[p].size() * 6);
            sc_v[p] = static_cast<int>(rank_v_cnt[p]);
            sd_h[p] = static_cast<int>(tot_sh);
            sd_v[p] = static_cast<int>(tot_sv);
            tot_sh += sc_h[p];
            tot_sv += sc_v[p];
        }
        MPI_Alltoall(sc_h.data(), 1, MPI_INT, rc_h.data(), 1, MPI_INT, comm);
        MPI_Alltoall(sc_v.data(), 1, MPI_INT, rc_v.data(), 1, MPI_INT, comm);
        std::size_t tot_rh = 0;
        tot_rv = 0;
        for (int p = 0; p < nprocs; ++p)
        {
            rd_h[p] = static_cast<int>(tot_rh);
            rd_v[p] = static_cast<int>(tot_rv);
            tot_rh += rc_h[p];
            tot_rv += rc_v[p];
        }

        // Flatten send_tiles with absolute offsets into flat_sv
        send_tiles.clear();
        for (int p = 0; p < nprocs; ++p)
            for (const auto &st : per_rank_send[p])
                send_tiles.push_back({st.lrow, st.lcol, st.r_len, st.c_len,
                                      static_cast<std::size_t>(sd_v[p]) + st.val_off});

        // Exchange headers ONCE
        std::vector<int> flat_sh(tot_sh), flat_rh(tot_rh);
        for (int p = 0; p < nprocs; ++p)
        {
            int *dst = flat_sh.data() + sd_h[p];
            for (const auto &h : send_hdrs[p])
            {
                *dst++ = h.I; *dst++ = h.J;
                *dst++ = h.r_off; *dst++ = h.c_off;
                *dst++ = h.r_len; *dst++ = h.c_len;
            }
        }
        MPI_Alltoallv(flat_sh.data(), sc_h.data(), sd_h.data(), MPI_INT,
                      flat_rh.data(), rc_h.data(), rd_h.data(), MPI_INT, comm);

        const std::size_t n_recv = tot_rh / 6;
        recv_tiles.resize(n_recv);
        std::size_t off = 0;
        for (std::size_t t = 0; t < n_recv; ++t)
        {
            const int I = flat_rh[6 * t + 0];
            const int J = flat_rh[6 * t + 1];
            const int r_off = flat_rh[6 * t + 2];
            const int c_off = flat_rh[6 * t + 3];
            const int r_len = flat_rh[6 * t + 4];
            const int c_len = flat_rh[6 * t + 5];
            recv_tiles[t] = {I, J, r_off, c_off, r_len, c_len, off};
            off += std::size_t(r_len) * c_len;
        }

        owned_pairs.clear();
        for (int I = 0; I < natom; ++I)
            for (int J = 0; J < natom; ++J)
                if (owner(I, J) == myid)
                    owned_pairs.emplace_back(I, J);

        plan_ready = true;
    }

    template <typename Tblacs>
    std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<double>>>
    extract_real_gamma(const Tblacs *blacs_in, int ld_in, MPI_Comm comm) const
    {
        ensure_plan(comm);

        // Step 1: OpenMP-parallel pure column-major sequential pack into flat_sv
        std::vector<double> flat_sv(tot_sv);
        const std::size_t n_send = send_tiles.size();
#pragma omp parallel for schedule(static) if(n_send >= 64)
        for (std::size_t t = 0; t < n_send; ++t)
        {
            const auto &st = send_tiles[t];
            double *dst_p = flat_sv.data() + st.val_off;
            for (int j = 0; j < st.c_len; ++j)
            {
                const Tblacs *col_src = blacs_in + std::size_t(st.lcol + j) * ld_in + st.lrow;
                double *col_dst = dst_p + std::size_t(j) * st.r_len;
                if constexpr (std::is_same_v<Tblacs, double>)
                    std::copy_n(col_src, st.r_len, col_dst);
                else
                    for (int i = 0; i < st.r_len; ++i)
                        col_dst[i] = col_src[i].real();
            }
        }

        // Step 2: Single MPI_Alltoallv (no header exchange needed)
        std::vector<double> flat_rv(tot_rv);
        MPI_Alltoallv(flat_sv.data(), sc_v.data(), sd_v.data(), MPI_DOUBLE,
                      flat_rv.data(), rc_v.data(), rd_v.data(), MPI_DOUBLE, comm);
        flat_sv.clear();
        flat_sv.shrink_to_fit();

        // Step 3: Allocate owned RI::Tensor<double> blocks
        std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<double>>> out;
        const std::array<int, 3> R0{0, 0, 0};
        std::vector<double *> pair_ptrs(std::size_t(natom) * natom, nullptr);
        for (const auto &[I, J] : owned_pairs)
        {
            const auto nI = static_cast<std::size_t>(atom_nb[I]);
            const auto nJ = static_cast<std::size_t>(atom_nb[J]);
            auto data = std::make_shared<std::valarray<double>>(0.0, nI * nJ);
            double *raw = &((*data)[0]);
            out[I][{J, R0}] = RI::Tensor<double>({nI, nJ}, std::move(data));
            pair_ptrs[std::size_t(I) * natom + J] = raw;
        }

        // Step 4: OpenMP-parallel L1-cache transpose from col-major tile -> row-major RI::Tensor
        const std::size_t n_recv = recv_tiles.size();
#pragma omp parallel for schedule(static) if(n_recv >= 64)
        for (std::size_t t = 0; t < n_recv; ++t)
        {
            const auto &rt = recv_tiles[t];
            const int stride = atom_nb[rt.J];
            const double *src = flat_rv.data() + rt.val_off;
            double *dst = pair_ptrs[std::size_t(rt.I) * natom + rt.J];
            for (int j = 0; j < rt.c_len; ++j)
            {
                const double *col_src = src + std::size_t(j) * rt.r_len;
                double *col_dst = dst + std::size_t(rt.r_off) * stride + (rt.c_off + j);
                for (int i = 0; i < rt.r_len; ++i)
                    col_dst[std::size_t(i) * stride] = col_src[i];
            }
        }
        return out;
    }
};
#endif

}  // namespace direct_2d
}  // namespace librpa_int
