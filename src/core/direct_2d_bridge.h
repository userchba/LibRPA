#pragma once

#include <mpi.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <valarray>
#include <vector>

#include "../math/complexmatrix.h"
#include "../math/lapack_connector.h"
#include "../math/matrix_m.h"
#include "../math/scalapack_connector.h"
#include "../math/vector3_order.h"
#include "../mpi/base_blacs.h"
#include "../mpi/base_mpi.h"
#include "atom.h"
#include "atomic_basis.h"
#include "abf_pack.h"
#include "meanfield.h"

#ifdef LIBRPA_USE_LIBRI
#include <RI/global/Tensor.h>
#endif

namespace librpa_int
{
class Chi0;

namespace direct_2d
{
// Column-packed upper-triangle layout (g_row <= g_col) for a square 2D BLACS real symmetric tile.
// For each local column j, owned rows i with g_row(i) <= g_col(j) form a contiguous prefix
// [0, col_count[j]), halving host RAM for Gamma chi0(iw) and Wc(iw)/Wc(tau).
struct SymPackedLayout
{
    int m_loc = 0;
    int n_loc = 0;
    int lld = 1;
    std::size_t packed_size = 0;
    std::vector<int> col_count;
    std::vector<std::size_t> col_off;
    std::vector<std::uint8_t> has_diag;

    void init(const ArrayDesc &desc)
    {
        m_loc = desc.m_loc();
        n_loc = desc.n_loc();
        lld = std::max(1, desc.lld());
        std::vector<int> g_rows(m_loc);
        for (int i = 0; i < m_loc; ++i) g_rows[i] = desc.indx_l2g_r(i);
        col_count.resize(n_loc);
        col_off.resize(n_loc);
        has_diag.resize(n_loc);
        std::size_t off = 0;
        for (int j = 0; j < n_loc; ++j)
        {
            const int gj = desc.indx_l2g_c(j);
            const auto it = std::upper_bound(g_rows.begin(), g_rows.end(), gj);
            const int cnt = static_cast<int>(it - g_rows.begin());
            col_count[j] = cnt;
            col_off[j] = off;
            has_diag[j] = (cnt > 0 && g_rows[cnt - 1] == gj) ? 1 : 0;
            off += static_cast<std::size_t>(cnt);
        }
        packed_size = off;
    }

    void pack(const double *full_col, double *packed) const
    {
#pragma omp parallel for schedule(static) if(packed_size >= 32768)
        for (int j = 0; j < n_loc; ++j)
        {
            const int cnt = col_count[j];
            if (cnt > 0)
                std::copy_n(full_col + std::size_t(j) * lld, cnt, packed + col_off[j]);
        }
    }

    void axpy_from_full(double alpha, const double *full_col, double *packed) const
    {
#pragma omp parallel for schedule(static) if(packed_size >= 32768)
        for (int j = 0; j < n_loc; ++j)
        {
            const int cnt = col_count[j];
            const double *src = full_col + std::size_t(j) * lld;
            double *dst = packed + col_off[j];
            for (int i = 0; i < cnt; ++i) dst[i] += alpha * src[i];
        }
    }

    // Fill upper_col with strict upper triangle, half the diagonal, and zeros below.
    void unpack_upper_half_diag(const double *packed, double *upper_col) const
    {
        const std::size_t total = std::size_t(lld) * n_loc;
#pragma omp parallel for schedule(static) if(total >= 32768)
        for (int j = 0; j < n_loc; ++j)
        {
            double *dst = upper_col + std::size_t(j) * lld;
            const int cnt = col_count[j];
            if (cnt > 0)
            {
                std::copy_n(packed + col_off[j], cnt, dst);
                if (has_diag[j]) dst[cnt - 1] *= 0.5;
            }
            if (cnt < m_loc) std::fill_n(dst + cnt, m_loc - cnt, 0.0);
        }
    }

    // Reconstruct the full symmetric local matrix on host via ScaLAPACK pdgeadd.
    Matd unpack_full_host(const double *packed, const ArrayDesc &desc) const
    {
        Matd upper(m_loc, n_loc, MAJOR::COL);
        Matd full(m_loc, n_loc, MAJOR::COL);
        unpack_upper_half_diag(packed, upper.ptr());
        const std::size_t n = upper.size();
        if (n > 0) std::copy_n(upper.ptr(), n, full.ptr());
        ScalapackConnector::pgeadd_f('T', desc.m(), desc.n(), 1.0, upper.ptr(), 1, 1, desc.desc,
                                     1.0, full.ptr(), 1, 1, desc.desc);
        return full;
    }
};

struct BlacsChi0Entry
{
    ArrayDesc desc;
    std::map<double, std::map<Vector3_Order<double>, Matz>> blocks;
    //! Used instead of blocks if chi0(i omega) is real.
    std::map<double, std::map<Vector3_Order<double>, Matd>> real_blocks;
    //! Upper-triangle packed real symmetric Gamma tiles (g_row <= g_col).
    std::map<double, std::map<Vector3_Order<double>, std::vector<double>>> real_sym_blocks;
    //! Lazy per-frequency real BLACS provider (e.g. sparse full-ABF frequency streaming).
    std::function<Matd(double, const Vector3_Order<double> &)> stream_real_block;
    std::set<double> stream_freqs;
    Vector3_Order<double> stream_q;
};

inline std::map<const Chi0 *, BlacsChi0Entry> &blacs_chi0_registry()
{
    static std::map<const Chi0 *, BlacsChi0Entry> reg;
    return reg;
}

inline void store_blacs_chi0(const Chi0 *key, const ArrayDesc &desc,
                             std::map<double, std::map<Vector3_Order<double>, Matz>> &&blocks,
                             std::map<double, std::map<Vector3_Order<double>, Matd>> &&real_blocks)
{
    auto &entry = blacs_chi0_registry()[key];
    entry.desc = desc;
    entry.blocks = std::move(blocks);
    entry.real_blocks = std::move(real_blocks);
    entry.real_sym_blocks.clear();
    entry.stream_real_block = nullptr;
    entry.stream_freqs.clear();
}

inline void store_blacs_chi0_sym(
    const Chi0 *key, const ArrayDesc &desc,
    std::map<double, std::map<Vector3_Order<double>, std::vector<double>>> &&real_sym_blocks)
{
    auto &entry = blacs_chi0_registry()[key];
    entry.desc = desc;
    entry.blocks.clear();
    entry.real_blocks.clear();
    entry.real_sym_blocks = std::move(real_sym_blocks);
    entry.stream_real_block = nullptr;
    entry.stream_freqs.clear();
}

inline void store_blacs_chi0_stream(
    const Chi0 *key, const ArrayDesc &desc, const std::vector<double> &freqs,
    const Vector3_Order<double> &q,
    std::function<Matd(double, const Vector3_Order<double> &)> provider)
{
    auto &entry = blacs_chi0_registry()[key];
    entry.desc = desc;
    entry.blocks.clear();
    entry.real_blocks.clear();
    entry.real_sym_blocks.clear();
    entry.stream_real_block = std::move(provider);
    entry.stream_freqs = std::set<double>(freqs.begin(), freqs.end());
    entry.stream_q = q;
}

inline bool has_blacs_chi0(const Chi0 *key, double freq, const Vector3_Order<double> &q)
{
    const auto &reg = blacs_chi0_registry();
    auto it = reg.find(key);
    if (it == reg.end()) return false;
    const auto holds = [&](const auto &blocks) {
        const auto fit = blocks.find(freq);
        return fit != blocks.end() && fit->second.count(q) > 0;
    };
    const bool has_stream = it->second.stream_real_block &&
                            it->second.stream_freqs.count(freq) > 0 &&
                            q == it->second.stream_q;
    return holds(it->second.blocks) || holds(it->second.real_blocks) ||
           holds(it->second.real_sym_blocks) || has_stream;
}

inline bool has_blacs_chi0_sym(const Chi0 *key, double freq, const Vector3_Order<double> &q)
{
    const auto &reg = blacs_chi0_registry();
    auto it = reg.find(key);
    if (it == reg.end()) return false;
    const auto fit = it->second.real_sym_blocks.find(freq);
    return fit != it->second.real_sym_blocks.end() && fit->second.count(q) > 0;
}

inline const ArrayDesc &get_blacs_chi0_desc(const Chi0 *key)
{
    return blacs_chi0_registry().at(key).desc;
}

inline std::vector<double> take_blacs_chi0_sym(const Chi0 *key, double freq,
                                               const Vector3_Order<double> &q)
{
    auto &reg = blacs_chi0_registry();
    auto &entry = reg.at(key);
    auto fit = entry.real_sym_blocks.find(freq);
    auto qit = fit->second.find(q);
    auto packed = std::move(qit->second);
    fit->second.erase(qit);
    if (fit->second.empty()) entry.real_sym_blocks.erase(fit);
    if (entry.blocks.empty() && entry.real_blocks.empty() && entry.real_sym_blocks.empty())
        reg.erase(key);
    return packed;
}

inline Matd take_blacs_chi0_real(const Chi0 *key, double freq, const Vector3_Order<double> &q)
{
    auto &reg = blacs_chi0_registry();
    auto &entry = reg.at(key);
    const auto take = [&](auto &blocks) {
        auto fit = blocks.find(freq);
        auto qit = fit->second.find(q);
        auto block = std::move(qit->second);
        fit->second.erase(qit);
        if (fit->second.empty()) blocks.erase(fit);
        return block;
    };
    Matd out;
    if (entry.stream_real_block && entry.stream_freqs.count(freq) > 0 && q == entry.stream_q)
    {
        entry.stream_freqs.erase(freq);
        out = entry.stream_real_block(freq, q);
        if (entry.stream_freqs.empty()) entry.stream_real_block = nullptr;
    }
    else if (entry.real_sym_blocks.count(freq))
    {
        const auto packed = take(entry.real_sym_blocks);
        SymPackedLayout layout;
        layout.init(entry.desc);
        out = layout.unpack_full_host(packed.data(), entry.desc);
    }
    else if (entry.real_blocks.count(freq))
    {
        out = take(entry.real_blocks);
    }
    else
    {
        const auto block = take(entry.blocks);
        out = Matd(block.nr(), block.nc(), block.major());
        const std::size_t n = block.size();
        const auto *src = block.ptr();
        double *dst = out.ptr();
#pragma omp parallel for schedule(static) if(n >= 65536)
        for (std::size_t k = 0; k < n; ++k) dst[k] = src[k].real();
    }
    if (entry.blocks.empty() && entry.real_blocks.empty() && entry.real_sym_blocks.empty() &&
        entry.stream_freqs.empty())
        reg.erase(key);
    return out;
}

inline Matz take_blacs_chi0(const Chi0 *key, double freq, const Vector3_Order<double> &q)
{
    auto &reg = blacs_chi0_registry();
    auto &entry = reg.at(key);
    const auto take = [&](auto &blocks) {
        auto fit = blocks.find(freq);
        auto qit = fit->second.find(q);
        auto block = std::move(qit->second);
        fit->second.erase(qit);
        if (fit->second.empty()) blocks.erase(fit);
        return block;
    };
    Matz out;
    if (entry.stream_real_block && entry.stream_freqs.count(freq) > 0 && q == entry.stream_q)
    {
        entry.stream_freqs.erase(freq);
        const auto block = entry.stream_real_block(freq, q);
        if (entry.stream_freqs.empty()) entry.stream_real_block = nullptr;
        out = Matz(block.nr(), block.nc(), block.major());
        const std::size_t n = block.size();
        const double *src = block.ptr();
        auto *dst = out.ptr();
#pragma omp parallel for schedule(static) if(n >= 65536)
        for (std::size_t k = 0; k < n; ++k) dst[k] = src[k];
    }
    else if (entry.real_sym_blocks.count(freq))
    {
        const auto packed = take(entry.real_sym_blocks);
        SymPackedLayout layout;
        layout.init(entry.desc);
        const auto block = layout.unpack_full_host(packed.data(), entry.desc);
        out = Matz(block.nr(), block.nc(), block.major());
        const std::size_t n = block.size();
        const double *src = block.ptr();
        auto *dst = out.ptr();
#pragma omp parallel for schedule(static) if(n >= 65536)
        for (std::size_t k = 0; k < n; ++k) dst[k] = src[k];
    }
    else if (entry.real_blocks.count(freq))
    {
        const auto block = take(entry.real_blocks);
        out = Matz(block.nr(), block.nc(), block.major());
        const std::size_t n = block.size();
        const double *src = block.ptr();
        auto *dst = out.ptr();
#pragma omp parallel for schedule(static) if(n >= 65536)
        for (std::size_t k = 0; k < n; ++k) dst[k] = src[k];
    }
    else
        out = take(entry.blocks);
    if (entry.blocks.empty() && entry.real_blocks.empty() && entry.real_sym_blocks.empty() &&
        entry.stream_freqs.empty())
        reg.erase(key);
    return out;
}

inline void clear_blacs_chi0(const Chi0 *key)
{
    blacs_chi0_registry().erase(key);
}

// Room for n numbers. Real ones are left uninitialized, std::vector would fill them serially.
template <typename T>
std::unique_ptr<T[]> host_room(std::size_t n)
{
    return std::unique_ptr<T[]>(new T[n]);
}

// Precomputed mapping from global atom indices to 2D BLACS (pr, pc) sub-runs.
struct BlacsAtomScatterPlan
{
    struct Run { int offset, local, length, global; };
    int nprows = 0, npcols = 0, nprocs = 0, myid = 0;
    int m_loc = 0, n_loc = 0, nb = 0, n_total = 0;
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
        nb = desc.nb();
        n_total = as_int(basis.nb_total);
        pnum.resize(nprows * npcols);
        for (int pr = 0; pr < nprows; ++pr)
            for (int pc = 0; pc < npcols; ++pc)
                pnum[pr * npcols + pc] = blacs_h.get_pnum(pr, pc);

        const int natom = as_int(basis.n_atoms);
        const int mb = desc.mb();
        const int irsrc = desc.irsrc(), icsrc = desc.icsrc();
        row_runs.assign(natom, std::vector<std::vector<Run>>(nprows));
        col_runs.assign(natom, std::vector<std::vector<Run>>(npcols));

        for (int g = 0; g < n_total; ++g)
        {
            int atom = 0, off = 0;
            basis.get_local_index(g, atom, off);
            const int br = g / mb;
            const int pr = (irsrc + br) % nprows;
            const int lrow = (br / nprows) * mb + (g % mb);
            auto &vr = row_runs[atom][pr];
            if (vr.empty() || off != vr.back().offset + vr.back().length ||
                lrow != vr.back().local + vr.back().length)
                vr.push_back({off, lrow, 1, g});
            else
                ++vr.back().length;

            const int bc = g / nb;
            const int pc = (icsrc + bc) % npcols;
            const int lcol = (bc / npcols) * nb + (g % nb);
            auto &vc = col_runs[atom][pc];
            if (vc.empty() || off != vc.back().offset + vc.back().length ||
                lcol != vc.back().local + vc.back().length)
                vc.push_back({off, lcol, 1, g});
            else
                ++vc.back().length;
        }
    }

    // Scatter global columns [col_begin, col_end) into a BLACS panel tile (m_loc x panel_n_loc).
    // col_begin must be a multiple of nb * npcols so process column ownership matches the full grid.
    // If to_clear is non-null, it is cleared right after packing (before MPI_Alltoallv).
    template <typename Tdata, typename Tblacs, typename LocalChi0Map>
    std::unique_ptr<Tblacs[]> scatter_gamma_upper_to_blacs_panel(const LocalChi0Map &local_chi0s,
                                                                 double factor,
                                                                 int ld_out,
                                                                 int panel_n_loc,
                                                                 int col_begin,
                                                                 int col_end,
                                                                 MPI_Comm comm,
                                                                 LocalChi0Map *to_clear = nullptr) const
    {
        const int stride_cols = nb * npcols;
        if (stride_cols <= 0 || col_begin < 0 || col_end < col_begin || col_end > n_total ||
            (col_begin % stride_cols) != 0)
            throw std::invalid_argument("BlacsAtomScatterPlan panel range must align to nb * npcols");
        const int col_local_shift = (col_begin / stride_cols) * nb;
        const std::size_t total_out = std::size_t(ld_out) * panel_n_loc;
        auto blacs_out = host_room<Tblacs>(total_out);
#pragma omp parallel for schedule(static) if(total_out >= 65536)
        for (std::size_t k = 0; k < total_out; ++k) blacs_out[k] = Tblacs{};

        // Chunk MPI_Alltoallv across aligned column sub-stripes to bound flat_sv + flat_rv peak.
        double chunk_mb = 128.0;
        if (const char *env = std::getenv("LIBRPA_SCATTER_CHUNK_MB"))
            chunk_mb = std::atof(env);
        const int n_panel_strides = std::max(1, (col_end - col_begin + stride_cols - 1) / stride_cols);
        int n_chunks = 1;
        if (chunk_mb > 0.0 && n_panel_strides > 1)
        {
            double max_panel_bytes = static_cast<double>(total_out) * sizeof(Tblacs);
            MPI_Allreduce(MPI_IN_PLACE, &max_panel_bytes, 1, MPI_DOUBLE, MPI_MAX, comm);
            const double budget = chunk_mb * 1024.0 * 1024.0;
            n_chunks = std::max(1, std::min(n_panel_strides,
                                            static_cast<int>(std::ceil(max_panel_bytes / budget))));
        }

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

        MPI_Datatype vtype = std::is_same_v<Tblacs, double> ? MPI_DOUBLE : MPI_CXX_DOUBLE_COMPLEX;
        for (int chk = 0; chk < n_chunks; ++chk)
        {
            const int sub_c0 = col_begin + ((n_panel_strides * chk) / n_chunks) * stride_cols;
            const int sub_c1 = std::min(col_end,
                                        col_begin + ((n_panel_strides * (chk + 1)) / n_chunks) * stride_cols);
            if (sub_c0 >= sub_c1)
            {
                if (to_clear && chk + 1 == n_chunks) to_clear->clear();
                continue;
            }

            std::vector<std::vector<TileHdr>> send_hdrs(nprocs);
            std::vector<std::size_t> rank_v_cnt(nprocs, 0);
            std::vector<PackTask> tasks;
            tasks.reserve(16384);

            auto push_block = [&](int row_atom, int col_atom, const Tdata *src, int stride, bool reflect) {
                for (int pc = 0; pc < npcols; ++pc)
                {
                    const auto &crs = col_runs[col_atom][pc];
                    if (crs.empty()) continue;
                    for (const auto &cr : crs)
                    {
                        const int g0 = std::max(cr.global, sub_c0);
                        const int g1 = std::min(cr.global + cr.length, sub_c1);
                        if (g0 >= g1) continue;
                        const int c_off = cr.offset + (g0 - cr.global);
                        const int c_len = g1 - g0;
                        const int lcol = cr.local + (g0 - cr.global) - col_local_shift;
                        for (int pr = 0; pr < nprows; ++pr)
                        {
                            const auto &rrs = row_runs[row_atom][pr];
                            if (rrs.empty()) continue;
                            const int dst = pnum[pr * npcols + pc];
                            auto &hdrs = send_hdrs[dst];
                            for (const auto &rr : rrs)
                            {
                                hdrs.push_back({rr.local, lcol, rr.length, c_len});
                                tasks.push_back({src, stride, rr.offset, c_off, rr.length, c_len,
                                                 dst, reflect, rank_v_cnt[dst]});
                                rank_v_cnt[dst] += std::size_t(rr.length) * c_len;
                            }
                        }
                    }
                }
            };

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
                    push_block(I, J, src, stride, false);
                    if (I < J) push_block(J, I, src, stride, true);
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

            // Pass 2: OpenMP-parallel direct pack into single flat_sv buffer
            auto flat_sv = host_room<Tblacs>(tot_sv);
            const std::size_t n_tasks = tasks.size();
#pragma omp parallel for schedule(static) if(n_tasks >= 64)
            for (std::size_t t = 0; t < n_tasks; ++t)
            {
                const auto &tk = tasks[t];
                Tblacs *dst_p = flat_sv.get() + sd_v[tk.dst] + tk.val_off;
                if (!tk.reflect)
                {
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
            if (to_clear && chk + 1 == n_chunks) to_clear->clear();

            auto flat_rv = host_room<Tblacs>(tot_rv);
            MPI_Alltoallv(flat_sv.get(), sc_v.data(), sd_v.data(), vtype,
                          flat_rv.get(), rc_v.data(), rd_v.data(), vtype, comm);
            flat_sv.reset();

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
                const Tblacs *src = flat_rv.get() + tile_val_off[t];
                for (int j = 0; j < clen; ++j)
                    std::copy_n(src + std::size_t(j) * rlen, rlen,
                                blacs_out.get() + std::size_t(lcol + j) * ld_out + lrow);
            }
        }
        return blacs_out;
    }

    // Chunked direct scatter from atpair_k_cplx_mat_t (real part, upper I<=J mirrored to J>I)
    // into a preallocated column-major 2D BLACS tile without copying Coulomb blocks into RI::Tensor.
    template <typename CoulMap>
    void scatter_coulomb_gamma_upper_to_blacs(const CoulMap &coulomb,
                                              const Vector3_Order<double> &q,
                                              double *blacs_out,
                                              int ld_out,
                                              MPI_Comm comm) const
    {
        const int stride_cols = nb * npcols;
        const std::size_t total_out = std::size_t(ld_out) * n_loc;
#pragma omp parallel for schedule(static) if(total_out >= 65536)
        for (std::size_t k = 0; k < total_out; ++k) blacs_out[k] = 0.0;

        double chunk_mb = 128.0;
        if (const char *env = std::getenv("LIBRPA_SCATTER_CHUNK_MB"))
            chunk_mb = std::atof(env);
        const int n_panel_strides = std::max(1, (n_total + stride_cols - 1) / stride_cols);
        int n_chunks = 1;
        if (chunk_mb > 0.0 && n_panel_strides > 1)
        {
            double max_panel_bytes = static_cast<double>(total_out) * sizeof(double);
            MPI_Allreduce(MPI_IN_PLACE, &max_panel_bytes, 1, MPI_DOUBLE, MPI_MAX, comm);
            const double budget = chunk_mb * 1024.0 * 1024.0;
            n_chunks = std::max(1, std::min(n_panel_strides,
                                            static_cast<int>(std::ceil(max_panel_bytes / budget))));
        }

        struct TileHdr { int lrow, lcol, rlen, clen; };
        struct PackTask
        {
            const std::complex<double> *src;
            int stride;
            int r_off, c_off, r_len, c_len;
            int dst;
            bool reflect;
            std::size_t val_off;
        };

        for (int chk = 0; chk < n_chunks; ++chk)
        {
            const int sub_c0 = ((n_panel_strides * chk) / n_chunks) * stride_cols;
            const int sub_c1 = std::min(n_total, ((n_panel_strides * (chk + 1)) / n_chunks) * stride_cols);
            if (sub_c0 >= sub_c1) continue;

            std::vector<std::vector<TileHdr>> send_hdrs(nprocs);
            std::vector<std::size_t> rank_v_cnt(nprocs, 0);
            std::vector<PackTask> tasks;
            tasks.reserve(16384);

            auto push_block = [&](int row_atom, int col_atom, const std::complex<double> *src, int stride, bool reflect) {
                for (int pc = 0; pc < npcols; ++pc)
                {
                    const auto &crs = col_runs[col_atom][pc];
                    if (crs.empty()) continue;
                    for (const auto &cr : crs)
                    {
                        const int g0 = std::max(cr.global, sub_c0);
                        const int g1 = std::min(cr.global + cr.length, sub_c1);
                        if (g0 >= g1) continue;
                        const int c_off = cr.offset + (g0 - cr.global);
                        const int c_len = g1 - g0;
                        const int lcol = cr.local + (g0 - cr.global);
                        for (int pr = 0; pr < nprows; ++pr)
                        {
                            const auto &rrs = row_runs[row_atom][pr];
                            if (rrs.empty()) continue;
                            const int dst = pnum[pr * npcols + pc];
                            auto &hdrs = send_hdrs[dst];
                            for (const auto &rr : rrs)
                            {
                                hdrs.push_back({rr.local, lcol, rr.length, c_len});
                                tasks.push_back({src, stride, rr.offset, c_off, rr.length, c_len,
                                                 dst, reflect, rank_v_cnt[dst]});
                                rank_v_cnt[dst] += std::size_t(rr.length) * c_len;
                            }
                        }
                    }
                }
            };

            for (const auto &[I_raw, rights] : coulomb)
            {
                const int I = static_cast<int>(I_raw);
                for (const auto &[J_raw, points] : rights)
                {
                    const int J = static_cast<int>(J_raw);
                    if (I > J) continue;
                    const auto &vq = points.at(q);
                    if (!vq || vq->size == 0) continue;
                    const int stride = vq->nc;
                    const auto *src = vq->c;
                    push_block(I, J, src, stride, false);
                    if (I < J) push_block(J, I, src, stride, true);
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

            auto flat_sv = host_room<double>(tot_sv);
            const std::size_t n_tasks = tasks.size();
#pragma omp parallel for schedule(static) if(n_tasks >= 64)
            for (std::size_t t = 0; t < n_tasks; ++t)
            {
                const auto &tk = tasks[t];
                double *dst_p = flat_sv.get() + sd_v[tk.dst] + tk.val_off;
                if (!tk.reflect)
                {
                    for (int j = 0; j < tk.c_len; ++j)
                    {
                        const int c_idx = tk.c_off + j;
                        double *col_p = dst_p + std::size_t(j) * tk.r_len;
                        for (int i = 0; i < tk.r_len; ++i)
                            col_p[i] = tk.src[std::size_t(tk.r_off + i) * tk.stride + c_idx].real();
                    }
                }
                else
                {
                    for (int j = 0; j < tk.c_len; ++j)
                    {
                        const auto *row_src = tk.src + std::size_t(tk.c_off + j) * tk.stride + tk.r_off;
                        double *col_p = dst_p + std::size_t(j) * tk.r_len;
                        for (int i = 0; i < tk.r_len; ++i)
                            col_p[i] = row_src[i].real();
                    }
                }
            }
            tasks.clear(); tasks.shrink_to_fit();

            auto flat_rv = host_room<double>(tot_rv);
            MPI_Alltoallv(flat_sv.get(), sc_v.data(), sd_v.data(), MPI_DOUBLE,
                          flat_rv.get(), rc_v.data(), rd_v.data(), MPI_DOUBLE, comm);
            flat_sv.reset();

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
                const double *src = flat_rv.get() + tile_val_off[t];
                for (int j = 0; j < clen; ++j)
                    std::copy_n(src + std::size_t(j) * rlen, rlen,
                                blacs_out + std::size_t(lcol + j) * ld_out + lrow);
            }
        }
    }

    // Returns the local tile. The blocks are freed as soon as they are packed, and the tile is
    // allocated after the send buffer is gone.
    template <typename Tdata, typename Tblacs, typename LocalChi0Map>
    std::unique_ptr<Tblacs[]> scatter_gamma_upper_to_blacs(LocalChi0Map &&local_chi0s,
                                                           double factor,
                                                           int ld_out,
                                                           MPI_Comm comm) const
    {
        static_assert(!std::is_lvalue_reference_v<LocalChi0Map>, "the blocks are consumed");
        return scatter_gamma_upper_to_blacs_panel<Tdata, Tblacs>(
            local_chi0s, factor, ld_out, n_loc, 0, n_total, comm, &local_chi0s);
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
        int dst_cols, r_off, c_off, r_len, c_len;
        std::size_t val_off, pair_slot;
        bool transpose = false;
    };

    int nprows = 0, npcols = 0, nprocs = 0, myid = 0, natom = 0, nb = 0;
    // Rank contributions of the row and column atom (gdla_w_axes). Empty: cyclic owners.
    std::map<int, std::array<int, 2>> w_axes;
    std::vector<int> pnum;
    std::vector<AbfRun> local_row_runs, local_col_runs;
    std::vector<int> atom_nb, atom_global_off;
    // Optional symmetric natom x natom active-pair mask (empty = all pairs active).
    std::vector<std::uint8_t> active_pairs;

    mutable bool plan_ready = false;
    mutable std::vector<SendTile> send_tiles;
    mutable std::vector<RecvTile> recv_tiles;
    mutable std::vector<std::pair<int, int>> owned_pairs;
    mutable std::vector<int> sc_v, rc_v, sd_v, rd_v;
    mutable std::size_t tot_sv = 0, tot_rv = 0;

    struct PanelCommPlan
    {
        std::vector<SendTile> send_tiles;
        std::vector<RecvTile> recv_tiles;
        std::vector<int> sc_v, rc_v, sd_v, rd_v;
        std::size_t tot_sv = 0, tot_rv = 0;
    };
    mutable bool panel_plans_ready = false;
    mutable std::vector<PanelCommPlan> panel_plans;
    mutable std::vector<std::pair<int, int>> panel_owned_pairs;

    void init(const BlacsCtxtHandler &blacs_h, const ArrayDesc &desc, const AtomicBasis &basis)
    {
        nprows = blacs_h.nprows;
        npcols = blacs_h.npcols;
        nprocs = blacs_h.nprocs;
        myid = blacs_h.myid;
        natom = as_int(basis.n_atoms);
        nb = desc.nb();
        pnum.resize(nprows * npcols);
        for (int pr = 0; pr < nprows; ++pr)
            for (int pc = 0; pc < npcols; ++pc)
                pnum[pr * npcols + pc] = blacs_h.get_pnum(pr, pc);
        atom_nb.resize(natom);
        atom_global_off.resize(natom);
        int g = 0;
        for (int a = 0; a < natom; ++a)
        {
            atom_global_off[a] = g;
            atom_nb[a] = as_int(basis[a]);
            g += atom_nb[a];
        }
        local_row_runs = abf_runs(desc.m_loc(), basis, [&](int i) { return desc.indx_l2g_r(i); });
        local_col_runs = abf_runs(desc.n_loc(), basis, [&](int j) { return desc.indx_l2g_c(j); });
        w_axes.clear();
        active_pairs.clear();
        plan_ready = false;
        panel_plans_ready = false;
        panel_plans.clear();
        panel_owned_pairs.clear();
    }

    bool is_pair_active(int I, int J) const
    {
        return active_pairs.empty() || active_pairs[std::size_t(I) * natom + J] != 0;
    }

    void set_active_pairs(std::vector<std::uint8_t> mask)
    {
        if (mask.size() == std::size_t(natom) * natom &&
            std::all_of(mask.begin(), mask.end(), [](std::uint8_t v) { return v != 0; }))
            mask.clear();
        if (mask != active_pairs)
        {
            active_pairs = std::move(mask);
            plan_ready = false;
            panel_plans_ready = false;
        }
    }

    int owner(int I, int J) const
    {
        if (!w_axes.empty()) return w_axes.at(I)[0] + w_axes.at(J)[1];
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
                if (!is_pair_active(rr.atom, cr.atom)) continue;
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
        // Allocate metadata only for pairs received by this rank.
        owned_pairs.clear();
        std::map<std::pair<int, int>, std::size_t> slots;
        std::size_t off = 0;
        for (std::size_t t = 0; t < n_recv; ++t)
        {
            const int I = flat_rh[6 * t + 0];
            const int J = flat_rh[6 * t + 1];
            const int r_off = flat_rh[6 * t + 2];
            const int c_off = flat_rh[6 * t + 3];
            const int r_len = flat_rh[6 * t + 4];
            const int c_len = flat_rh[6 * t + 5];
            const auto slot = slots.emplace(std::make_pair(I, J), owned_pairs.size());
            if (slot.second) owned_pairs.emplace_back(I, J);
            recv_tiles[t] = {J, r_off, c_off, r_len, c_len, off, slot.first->second};
            off += std::size_t(r_len) * c_len;
        }

        plan_ready = true;
    }

    // Frees blacs_in as soon as it is packed.
    template <typename Tblacs>
    std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<double>>>
    extract_real_gamma(std::unique_ptr<Tblacs[]> blacs_in, int ld_in, MPI_Comm comm) const
    {
        ensure_plan(comm);

        // Step 1: OpenMP-parallel pure column-major sequential pack into flat_sv
        auto flat_sv = host_room<double>(tot_sv);
        const std::size_t n_send = send_tiles.size();
#pragma omp parallel for schedule(static) if(n_send >= 64)
        for (std::size_t t = 0; t < n_send; ++t)
        {
            const auto &st = send_tiles[t];
            double *dst_p = flat_sv.get() + st.val_off;
            for (int j = 0; j < st.c_len; ++j)
            {
                const Tblacs *col_src = blacs_in.get() + std::size_t(st.lcol + j) * ld_in + st.lrow;
                double *col_dst = dst_p + std::size_t(j) * st.r_len;
                if constexpr (std::is_same_v<Tblacs, double>)
                    std::copy_n(col_src, st.r_len, col_dst);
                else
                    for (int i = 0; i < st.r_len; ++i)
                        col_dst[i] = col_src[i].real();
            }
        }
        blacs_in.reset();

        // Step 2: Single MPI_Alltoallv (no header exchange needed)
        auto flat_rv = host_room<double>(tot_rv);
        MPI_Alltoallv(flat_sv.get(), sc_v.data(), sd_v.data(), MPI_DOUBLE,
                      flat_rv.get(), rc_v.data(), rd_v.data(), MPI_DOUBLE, comm);
        flat_sv.reset();

        // Step 3: Allocate owned RI::Tensor<double> blocks
        std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<double>>> out;
        const std::array<int, 3> R0{0, 0, 0};
        std::vector<double *> pair_ptrs;
        pair_ptrs.reserve(owned_pairs.size());
        for (const auto &[I, J] : owned_pairs)
        {
            const auto nI = static_cast<std::size_t>(atom_nb[I]);
            const auto nJ = static_cast<std::size_t>(atom_nb[J]);
            auto data = std::make_shared<std::valarray<double>>(0.0, nI * nJ);
            double *raw = &((*data)[0]);
            out[I][{J, R0}] = RI::Tensor<double>({nI, nJ}, std::move(data));
            pair_ptrs.push_back(raw);
        }

        // Step 4: OpenMP-parallel L1-cache transpose from col-major tile -> row-major RI::Tensor
        const std::size_t n_recv = recv_tiles.size();
#pragma omp parallel for schedule(static) if(n_recv >= 64)
        for (std::size_t t = 0; t < n_recv; ++t)
        {
            const auto &rt = recv_tiles[t];
            const int stride = atom_nb[rt.dst_cols];
            const double *src = flat_rv.get() + rt.val_off;
            double *dst = pair_ptrs[rt.pair_slot];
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

    mutable bool panel_plans_upper = false;

    std::vector<int> compute_panel_upper_row_ends(const std::vector<std::pair<int, int>> &panels) const
    {
        const int total_n = natom > 0 ? atom_global_off[natom - 1] + atom_nb[natom - 1] : 0;
        std::vector<int> row_ends(panels.size(), total_n);
        for (std::size_t p = 0; p < panels.size(); ++p)
        {
            const int c0 = panels[p].first;
            const int c1 = panels[p].second;
            int r_end = 0;
            if (active_pairs.empty())
            {
                r_end = c1;
                for (int a = 0; a < natom; ++a)
                {
                    const int a0 = atom_global_off[a];
                    const int a1 = a0 + atom_nb[a];
                    if (a1 > c0 && a0 < c1 && a1 > r_end) r_end = a1;
                }
            }
            else
            {
                for (int b = 0; b < natom; ++b)
                {
                    const int b0 = atom_global_off[b];
                    const int b1 = b0 + atom_nb[b];
                    if (b1 <= c0 || b0 >= c1) continue;
                    for (int a = 0; a <= b; ++a)
                    {
                        if (!is_pair_active(a, b)) continue;
                        const int a1 = atom_global_off[a] + atom_nb[a];
                        if (a1 > r_end) r_end = a1;
                    }
                }
            }
            row_ends[p] = std::min(total_n, std::max(1, r_end));
        }
        return row_ends;
    }

    void ensure_panel_plans(const std::vector<std::pair<int, int>> &panels, MPI_Comm comm,
                            bool upper_only = false) const
    {
        if (panel_plans_ready && panel_plans.size() == panels.size() &&
            panel_plans_upper == upper_only)
            return;
        const int stride_cols = nb * npcols;
        panel_plans.clear();
        panel_plans.resize(panels.size());
        panel_owned_pairs.clear();
        std::map<std::pair<int, int>, std::size_t> slots;

        struct TileHdr { int I, J, r_off, c_off, r_len, c_len, flag; };
        for (std::size_t pidx = 0; pidx < panels.size(); ++pidx)
        {
            const int col_begin = panels[pidx].first;
            const int col_end = panels[pidx].second;
            if (stride_cols <= 0 || col_begin < 0 || col_end < col_begin ||
                (col_begin % stride_cols) != 0)
                throw std::invalid_argument("BlacsToGdlaWPlan panel range must align to nb * npcols");
            const int col_local_shift = (col_begin / stride_cols) * nb;
            auto &plan = panel_plans[pidx];

            std::vector<std::vector<TileHdr>> send_hdrs(nprocs);
            std::vector<std::vector<SendTile>> per_rank_send(nprocs);
            std::vector<std::size_t> rank_v_cnt(nprocs, 0);

            for (const auto &cr : local_col_runs)
            {
                const int cr_g0 = atom_global_off[cr.atom] + cr.offset;
                const int g0 = std::max(cr_g0, col_begin);
                const int g1 = std::min(cr_g0 + cr.length, col_end);
                if (g0 >= g1) continue;
                const int c_off = cr.offset + (g0 - cr_g0);
                const int c_len = g1 - g0;
                const int lcol = cr.local + (g0 - cr_g0) - col_local_shift;
                for (const auto &rr : local_row_runs)
                {
                    if (upper_only && rr.atom > cr.atom) continue;
                    const int I = rr.atom;
                    const int J = cr.atom;
                    if (!is_pair_active(I, J)) continue;
                    const int dst1 = owner(I, J);
                    if (!upper_only || I == J)
                    {
                        send_hdrs[dst1].push_back({I, J, rr.offset, c_off, rr.length, c_len, 0});
                        per_rank_send[dst1].push_back({rr.local, lcol, rr.length, c_len, rank_v_cnt[dst1]});
                        rank_v_cnt[dst1] += std::size_t(rr.length) * c_len;
                    }
                    else
                    {
                        const int dst2 = owner(J, I);
                        if (dst2 == dst1)
                        {
                            // Single rank owns both (I,J) and (J,I): send once, unpack normal + transposed.
                            send_hdrs[dst1].push_back({I, J, rr.offset, c_off, rr.length, c_len, 2});
                            per_rank_send[dst1].push_back({rr.local, lcol, rr.length, c_len, rank_v_cnt[dst1]});
                            rank_v_cnt[dst1] += std::size_t(rr.length) * c_len;
                        }
                        else
                        {
                            send_hdrs[dst1].push_back({I, J, rr.offset, c_off, rr.length, c_len, 0});
                            per_rank_send[dst1].push_back({rr.local, lcol, rr.length, c_len, rank_v_cnt[dst1]});
                            rank_v_cnt[dst1] += std::size_t(rr.length) * c_len;

                            send_hdrs[dst2].push_back({I, J, rr.offset, c_off, rr.length, c_len, 1});
                            per_rank_send[dst2].push_back({rr.local, lcol, rr.length, c_len, rank_v_cnt[dst2]});
                            rank_v_cnt[dst2] += std::size_t(rr.length) * c_len;
                        }
                    }
                }
            }

            std::vector<int> sc_h(nprocs), rc_h(nprocs), sd_h(nprocs), rd_h(nprocs);
            plan.sc_v.assign(nprocs, 0);
            plan.rc_v.assign(nprocs, 0);
            plan.sd_v.assign(nprocs, 0);
            plan.rd_v.assign(nprocs, 0);
            std::size_t tot_sh = 0;
            plan.tot_sv = 0;
            for (int p = 0; p < nprocs; ++p)
            {
                sc_h[p] = static_cast<int>(send_hdrs[p].size() * 7);
                plan.sc_v[p] = static_cast<int>(rank_v_cnt[p]);
                sd_h[p] = static_cast<int>(tot_sh);
                plan.sd_v[p] = static_cast<int>(plan.tot_sv);
                tot_sh += sc_h[p];
                plan.tot_sv += plan.sc_v[p];
            }
            MPI_Alltoall(sc_h.data(), 1, MPI_INT, rc_h.data(), 1, MPI_INT, comm);
            MPI_Alltoall(plan.sc_v.data(), 1, MPI_INT, plan.rc_v.data(), 1, MPI_INT, comm);
            std::size_t tot_rh = 0;
            plan.tot_rv = 0;
            for (int p = 0; p < nprocs; ++p)
            {
                rd_h[p] = static_cast<int>(tot_rh);
                plan.rd_v[p] = static_cast<int>(plan.tot_rv);
                tot_rh += rc_h[p];
                plan.tot_rv += plan.rc_v[p];
            }

            for (int p = 0; p < nprocs; ++p)
                for (const auto &st : per_rank_send[p])
                    plan.send_tiles.push_back({st.lrow, st.lcol, st.r_len, st.c_len,
                                               static_cast<std::size_t>(plan.sd_v[p]) + st.val_off});

            std::vector<int> flat_sh(tot_sh), flat_rh(tot_rh);
            for (int p = 0; p < nprocs; ++p)
            {
                int *dst = flat_sh.data() + sd_h[p];
                for (const auto &h : send_hdrs[p])
                {
                    *dst++ = h.I; *dst++ = h.J;
                    *dst++ = h.r_off; *dst++ = h.c_off;
                    *dst++ = h.r_len; *dst++ = h.c_len;
                    *dst++ = h.flag;
                }
            }
            MPI_Alltoallv(flat_sh.data(), sc_h.data(), sd_h.data(), MPI_INT,
                          flat_rh.data(), rc_h.data(), rd_h.data(), MPI_INT, comm);

            const std::size_t n_recv = tot_rh / 7;
            plan.recv_tiles.reserve(n_recv);
            std::size_t off = 0;
            for (std::size_t t = 0; t < n_recv; ++t)
            {
                const int I = flat_rh[7 * t + 0];
                const int J = flat_rh[7 * t + 1];
                const int r_off = flat_rh[7 * t + 2];
                const int c_off = flat_rh[7 * t + 3];
                const int r_len = flat_rh[7 * t + 4];
                const int c_len = flat_rh[7 * t + 5];
                const int flag = flat_rh[7 * t + 6];
                if (flag == 0 || flag == 2)
                {
                    const auto slot = slots.emplace(std::make_pair(I, J), panel_owned_pairs.size());
                    if (slot.second) panel_owned_pairs.emplace_back(I, J);
                    plan.recv_tiles.push_back({J, r_off, c_off, r_len, c_len, off, slot.first->second, false});
                }
                if (flag == 1 || flag == 2)
                {
                    const auto slot = slots.emplace(std::make_pair(J, I), panel_owned_pairs.size());
                    if (slot.second) panel_owned_pairs.emplace_back(J, I);
                    plan.recv_tiles.push_back({I, r_off, c_off, r_len, c_len, off, slot.first->second, true});
                }
                off += std::size_t(r_len) * c_len;
            }
        }
        panel_plans_upper = upper_only;
        panel_plans_ready = true;
    }

    std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<double>>>
    allocate_real_gamma_panels(const std::vector<std::pair<int, int>> &panels, MPI_Comm comm,
                               std::vector<double *> &pair_ptrs, bool upper_only = false) const
    {
        ensure_panel_plans(panels, comm, upper_only);
        std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<double>>> out;
        const std::array<int, 3> R0{0, 0, 0};
        pair_ptrs.clear();
        pair_ptrs.reserve(panel_owned_pairs.size());
        for (const auto &[I, J] : panel_owned_pairs)
        {
            const auto nI = static_cast<std::size_t>(atom_nb[I]);
            const auto nJ = static_cast<std::size_t>(atom_nb[J]);
            auto data = std::make_shared<std::valarray<double>>(0.0, nI * nJ);
            double *raw = &((*data)[0]);
            out[I][{J, R0}] = RI::Tensor<double>({nI, nJ}, std::move(data));
            pair_ptrs.push_back(raw);
        }
        return out;
    }

    bool panel_has_work(int panel_idx, MPI_Comm comm) const
    {
        const auto &plan = panel_plans.at(static_cast<std::size_t>(panel_idx));
        int local_work = (plan.tot_sv > 0 || plan.tot_rv > 0) ? 1 : 0;
        int global_work = 0;
        MPI_Allreduce(&local_work, &global_work, 1, MPI_INT, MPI_MAX, comm);
        return global_work != 0;
    }

    template <typename Tblacs>
    void extract_real_gamma_panel(int panel_idx, std::unique_ptr<Tblacs[]> panel_in, int ld_in,
                                  const std::vector<double *> &pair_ptrs, MPI_Comm comm) const
    {
        const auto &plan = panel_plans.at(static_cast<std::size_t>(panel_idx));
        auto flat_sv = host_room<double>(plan.tot_sv);
        const std::size_t n_send = plan.send_tiles.size();
#pragma omp parallel for schedule(static) if(n_send >= 64)
        for (std::size_t t = 0; t < n_send; ++t)
        {
            const auto &st = plan.send_tiles[t];
            double *dst_p = flat_sv.get() + st.val_off;
            for (int j = 0; j < st.c_len; ++j)
            {
                const Tblacs *col_src = panel_in.get() + std::size_t(st.lcol + j) * ld_in + st.lrow;
                double *col_dst = dst_p + std::size_t(j) * st.r_len;
                if constexpr (std::is_same_v<Tblacs, double>)
                    std::copy_n(col_src, st.r_len, col_dst);
                else
                    for (int i = 0; i < st.r_len; ++i)
                        col_dst[i] = col_src[i].real();
            }
        }
        panel_in.reset();

        auto flat_rv = host_room<double>(plan.tot_rv);
        MPI_Alltoallv(flat_sv.get(), plan.sc_v.data(), plan.sd_v.data(), MPI_DOUBLE,
                      flat_rv.get(), plan.rc_v.data(), plan.rd_v.data(), MPI_DOUBLE, comm);
        flat_sv.reset();

        const std::size_t n_recv = plan.recv_tiles.size();
#pragma omp parallel for schedule(static) if(n_recv >= 64)
        for (std::size_t t = 0; t < n_recv; ++t)
        {
            const auto &rt = plan.recv_tiles[t];
            const int stride = atom_nb[rt.dst_cols];
            const double *src = flat_rv.get() + rt.val_off;
            double *dst = pair_ptrs[rt.pair_slot];
            if (!rt.transpose)
            {
                for (int j = 0; j < rt.c_len; ++j)
                {
                    const double *col_src = src + std::size_t(j) * rt.r_len;
                    double *col_dst = dst + std::size_t(rt.r_off) * stride + (rt.c_off + j);
                    for (int i = 0; i < rt.r_len; ++i)
                        col_dst[std::size_t(i) * stride] = col_src[i];
                }
            }
            else
            {
                for (int j = 0; j < rt.c_len; ++j)
                {
                    const double *col_src = src + std::size_t(j) * rt.r_len;
                    double *row_dst = dst + std::size_t(rt.c_off + j) * stride + rt.r_off;
                    std::copy_n(col_src, rt.r_len, row_dst);
                }
            }
        }
    }
};
#endif


#ifdef LIBRPA_USE_LIBRI
inline int resolve_tau_groups(int nprocs, int ngrids)
{
    if (nprocs < 2 || ngrids < 2) return 1;
    if (const char *env = std::getenv("LIBRPA_TAU_GROUPS"))
    {
        const int req = std::atoi(env);
        if (req <= 1) return 1;
        if (nprocs % req == 0) return req;
        return 1;
    }
    // Default: node-local 4-DCU sub-groups when running across >= 2 nodes (nprocs >= 8).
    if (nprocs >= 8 && (nprocs % 4 == 0)) return nprocs / 4;
    return 1;
}

inline void mpi_reduce_sum_doubles(void *buf, std::size_t count_doubles, int root, MPI_Comm comm)
{
    if (count_doubles == 0) return;
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    double *ptr = reinterpret_cast<double *>(buf);
    constexpr std::size_t kChunk = static_cast<std::size_t>(1) << 27; // ~1 GB per chunk
    for (std::size_t off = 0; off < count_doubles; off += kChunk)
    {
        const int n = static_cast<int>(std::min(kChunk, count_doubles - off));
        if (rank == root)
            MPI_Reduce(MPI_IN_PLACE, ptr + off, n, MPI_DOUBLE, MPI_SUM, root, comm);
        else
            MPI_Reduce(ptr + off, nullptr, n, MPI_DOUBLE, MPI_SUM, root, comm);
    }
}

inline void mpi_ireduce_sum_doubles(void *buf, std::size_t count_doubles, int root, MPI_Comm comm,
                                    std::vector<MPI_Request> &reqs)
{
    if (count_doubles == 0) return;
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    double *ptr = reinterpret_cast<double *>(buf);
    constexpr std::size_t kChunk = static_cast<std::size_t>(1) << 27; // ~1 GB per chunk
    for (std::size_t off = 0; off < count_doubles; off += kChunk)
    {
        const int n = static_cast<int>(std::min(kChunk, count_doubles - off));
        MPI_Request req = MPI_REQUEST_NULL;
        if (rank == root)
            MPI_Ireduce(MPI_IN_PLACE, ptr + off, n, MPI_DOUBLE, MPI_SUM, root, comm, &req);
        else
            MPI_Ireduce(ptr + off, nullptr, n, MPI_DOUBLE, MPI_SUM, root, comm, &req);
        reqs.push_back(req);
    }
}

inline void mpi_bcast_doubles(double *buf, std::size_t count, int root, MPI_Comm comm)
{
    constexpr std::size_t kChunk = static_cast<std::size_t>(1) << 27;
    for (std::size_t off = 0; off < count; off += kChunk)
    {
        const int n = static_cast<int>(std::min(kChunk, count - off));
        MPI_Bcast(buf + off, n, MPI_DOUBLE, root, comm);
    }
}

inline void mpi_bcast_int64s(std::int64_t *buf, std::size_t count, int root, MPI_Comm comm)
{
    constexpr std::size_t kChunk = static_cast<std::size_t>(1) << 26;
    for (std::size_t off = 0; off < count; off += kChunk)
    {
        const int n = static_cast<int>(std::min(kChunk, count - off));
        MPI_Bcast(buf + off, n, MPI_INT64_T, root, comm);
    }
}

using RealRiTensorMap = std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<double>>>;

inline RealRiTensorMap allgather_ri_tensor_map_inter(MPI_Comm inter_comm, const RealRiTensorMap &local_map)
{
    int rank = 0, nprocs = 1;
    MPI_Comm_rank(inter_comm, &rank);
    MPI_Comm_size(inter_comm, &nprocs);
    if (nprocs <= 1) return local_map;

    RealRiTensorMap merged = local_map;
    for (int root = 0; root < nprocs; ++root)
    {
        std::vector<std::int64_t> headers;
        std::vector<double> payload;
        if (rank == root)
        {
            std::size_t total_elems = 0;
            std::size_t n_blocks = 0;
            for (const auto &[I, inner] : local_map)
                for (const auto &[JR, t] : inner)
                {
                    ++n_blocks;
                    total_elems += t.get_shape_all();
                }
            headers.reserve(n_blocks * 9);
            payload.reserve(total_elems);
            for (const auto &[I, inner] : local_map)
            {
                for (const auto &[JR, t] : inner)
                {
                    const auto &R = JR.second;
                    const std::int64_t ndim = static_cast<std::int64_t>(t.shape.size());
                    const std::int64_t s0 = ndim > 0 ? static_cast<std::int64_t>(t.shape[0]) : 0;
                    const std::int64_t s1 = ndim > 1 ? static_cast<std::int64_t>(t.shape[1]) : 1;
                    const std::int64_t s2 = ndim > 2 ? static_cast<std::int64_t>(t.shape[2]) : 1;
                    headers.push_back(I);
                    headers.push_back(JR.first);
                    headers.push_back(R[0]);
                    headers.push_back(R[1]);
                    headers.push_back(R[2]);
                    headers.push_back(ndim);
                    headers.push_back(s0);
                    headers.push_back(s1);
                    headers.push_back(s2);
                    const std::size_t sz = t.get_shape_all();
                    const double *src = t.ptr();
                    payload.insert(payload.end(), src, src + sz);
                }
            }
        }
        std::int64_t meta[2] = {static_cast<std::int64_t>(headers.size()),
                                static_cast<std::int64_t>(payload.size())};
        MPI_Bcast(meta, 2, MPI_INT64_T, root, inter_comm);
        const std::size_t hsz = static_cast<std::size_t>(meta[0]);
        const std::size_t psz = static_cast<std::size_t>(meta[1]);
        if (hsz == 0) continue;
        if (rank != root)
        {
            headers.resize(hsz);
            payload.resize(psz);
        }
        mpi_bcast_int64s(headers.data(), hsz, root, inter_comm);
        if (psz > 0) mpi_bcast_doubles(payload.data(), psz, root, inter_comm);
        if (rank != root)
        {
            std::size_t off = 0;
            for (std::size_t k = 0; k < hsz; k += 9)
            {
                const int I = static_cast<int>(headers[k]);
                const int J = static_cast<int>(headers[k + 1]);
                const std::array<int, 3> R{static_cast<int>(headers[k + 2]),
                                           static_cast<int>(headers[k + 3]),
                                           static_cast<int>(headers[k + 4])};
                const int ndim = static_cast<int>(headers[k + 5]);
                const std::size_t s0 = static_cast<std::size_t>(headers[k + 6]);
                const std::size_t s1 = static_cast<std::size_t>(headers[k + 7]);
                const std::size_t s2 = static_cast<std::size_t>(headers[k + 8]);
                RI::Shape_Vector shape;
                std::size_t sz = 1;
                if (ndim == 1) { shape = {s0}; sz = s0; }
                else if (ndim == 2) { shape = {s0, s1}; sz = s0 * s1; }
                else { shape = {s0, s1, s2}; sz = s0 * s1 * s2; }
                auto data = std::make_shared<std::valarray<double>>(sz);
                if (sz > 0) std::memcpy(&((*data)[0]), payload.data() + off, sz * sizeof(double));
                off += sz;
                merged[I][{J, R}] = RI::Tensor<double>(std::move(shape), std::move(data));
            }
        }
    }
    return merged;
}

template <typename CoulMapT>
inline CoulMapT allgather_coulomb_inter(MPI_Comm inter_comm, const CoulMapT &local_coul,
                                        const Vector3_Order<double> &q0)
{
    int rank = 0, nprocs = 1;
    MPI_Comm_rank(inter_comm, &rank);
    MPI_Comm_size(inter_comm, &nprocs);
    if (nprocs <= 1) return local_coul;

    CoulMapT merged;
    for (const auto &[I, inner] : local_coul)
        for (const auto &[J, qmap] : inner)
        {
            auto qit = qmap.find(q0);
            if (qit != qmap.end() && qit->second)
                merged[I][J][q0] = qit->second;
        }

    for (int root = 0; root < nprocs; ++root)
    {
        std::vector<std::int64_t> headers;
        std::vector<double> payload;
        if (rank == root)
        {
            std::size_t n_blocks = 0, total_cplx = 0;
            for (const auto &[I, inner] : local_coul)
                for (const auto &[J, qmap] : inner)
                {
                    auto qit = qmap.find(q0);
                    if (qit != qmap.end() && qit->second)
                    {
                        ++n_blocks;
                        total_cplx += static_cast<std::size_t>(qit->second->nr) * qit->second->nc;
                    }
                }
            headers.reserve(n_blocks * 4);
            payload.reserve(total_cplx * 2);
            for (const auto &[I, inner] : local_coul)
                for (const auto &[J, qmap] : inner)
                {
                    auto qit = qmap.find(q0);
                    if (qit != qmap.end() && qit->second)
                    {
                        const auto &mat = *qit->second;
                        headers.push_back(static_cast<std::int64_t>(I));
                        headers.push_back(static_cast<std::int64_t>(J));
                        headers.push_back(static_cast<std::int64_t>(mat.nr));
                        headers.push_back(static_cast<std::int64_t>(mat.nc));
                        const std::size_t nd = static_cast<std::size_t>(mat.nr) * mat.nc * 2;
                        const double *src = reinterpret_cast<const double *>(mat.c);
                        payload.insert(payload.end(), src, src + nd);
                    }
                }
        }
        std::int64_t meta[2] = {static_cast<std::int64_t>(headers.size()),
                                static_cast<std::int64_t>(payload.size())};
        MPI_Bcast(meta, 2, MPI_INT64_T, root, inter_comm);
        const std::size_t hsz = static_cast<std::size_t>(meta[0]);
        const std::size_t psz = static_cast<std::size_t>(meta[1]);
        if (hsz == 0) continue;
        if (rank != root)
        {
            headers.resize(hsz);
            payload.resize(psz);
        }
        mpi_bcast_int64s(headers.data(), hsz, root, inter_comm);
        if (psz > 0) mpi_bcast_doubles(payload.data(), psz, root, inter_comm);
        if (rank != root)
        {
            std::size_t off = 0;
            for (std::size_t k = 0; k < hsz; k += 4)
            {
                const atom_t I = static_cast<atom_t>(headers[k]);
                const atom_t J = static_cast<atom_t>(headers[k + 1]);
                const int nr = static_cast<int>(headers[k + 2]);
                const int nc = static_cast<int>(headers[k + 3]);
                auto sp = std::make_shared<ComplexMatrix>(nr, nc);
                const std::size_t nd = static_cast<std::size_t>(nr) * nc * 2;
                if (nd > 0) std::memcpy(sp->c, payload.data() + off, nd * sizeof(double));
                off += nd;
                merged[I][J][q0] = std::move(sp);
            }
        }
    }
    return merged;
}

template <typename SigcMapT>
inline void reduce_sigc_inter_to_group0(MPI_Comm inter_comm, int group_id,
                                        SigcMapT &sigc_is_f_IJ_R,
                                        int n_spins,
                                        const std::vector<double> &freq_nodes)
{
    int n_groups = 1;
    MPI_Comm_size(inter_comm, &n_groups);
    if (n_groups <= 1) return;

    const auto send_doubles = [&](const double *ptr, std::size_t count, int dst, int tag) {
        constexpr std::size_t kChunk = static_cast<std::size_t>(1) << 27;
        for (std::size_t off = 0; off < count; off += kChunk)
        {
            const int n = static_cast<int>(std::min(kChunk, count - off));
            MPI_Send(ptr + off, n, MPI_DOUBLE, dst, tag, inter_comm);
        }
    };
    const auto recv_doubles = [&](double *ptr, std::size_t count, int src, int tag) {
        constexpr std::size_t kChunk = static_cast<std::size_t>(1) << 27;
        for (std::size_t off = 0; off < count; off += kChunk)
        {
            const int n = static_cast<int>(std::min(kChunk, count - off));
            MPI_Recv(ptr + off, n, MPI_DOUBLE, src, tag, inter_comm, MPI_STATUS_IGNORE);
        }
    };

    for (int ispin = 0; ispin < n_spins; ++ispin)
    {
        for (std::size_t ifreq = 0; ifreq < freq_nodes.size(); ++ifreq)
        {
            const double omega = freq_nodes[ifreq];
            if (group_id != 0)
            {
                std::vector<std::int64_t> headers;
                std::vector<double> payload;
                auto it_s = sigc_is_f_IJ_R.find(ispin);
                if (it_s != sigc_is_f_IJ_R.end())
                {
                    auto it_b = it_s->second.find(0);
                    if (it_b != it_s->second.end())
                    {
                        auto it_k = it_b->second.find(0);
                        if (it_k != it_b->second.end())
                        {
                            auto it_w = it_k->second.find(omega);
                            if (it_w != it_k->second.end())
                            {
                                for (const auto &[IJ, rmap] : it_w->second)
                                    for (const auto &[R, mat] : rmap)
                                    {
                                        headers.push_back(static_cast<std::int64_t>(IJ.first));
                                        headers.push_back(static_cast<std::int64_t>(IJ.second));
                                        headers.push_back(R.x);
                                        headers.push_back(R.y);
                                        headers.push_back(R.z);
                                        headers.push_back(mat.nr());
                                        headers.push_back(mat.nc());
                                        const std::size_t nd = std::size_t(mat.nr()) * mat.nc() * 2;
                                        const double *src = reinterpret_cast<const double *>(mat.ptr());
                                        payload.insert(payload.end(), src, src + nd);
                                    }
                            }
                        }
                    }
                }
                std::int64_t meta[2] = {static_cast<std::int64_t>(headers.size()),
                                        static_cast<std::int64_t>(payload.size())};
                MPI_Send(meta, 2, MPI_INT64_T, 0, 100, inter_comm);
                if (!headers.empty())
                {
                    MPI_Send(headers.data(), static_cast<int>(headers.size()), MPI_INT64_T, 0, 101, inter_comm);
                    send_doubles(payload.data(), payload.size(), 0, 102);
                }
            }
            else
            {
                auto &dst_w = sigc_is_f_IJ_R[ispin][0][0][omega];
                for (int g = 1; g < n_groups; ++g)
                {
                    std::int64_t meta[2] = {0, 0};
                    MPI_Recv(meta, 2, MPI_INT64_T, g, 100, inter_comm, MPI_STATUS_IGNORE);
                    const std::size_t hsz = static_cast<std::size_t>(meta[0]);
                    const std::size_t psz = static_cast<std::size_t>(meta[1]);
                    if (hsz == 0) continue;
                    std::vector<std::int64_t> headers(hsz);
                    std::vector<double> payload(psz);
                    MPI_Recv(headers.data(), static_cast<int>(hsz), MPI_INT64_T, g, 101, inter_comm, MPI_STATUS_IGNORE);
                    recv_doubles(payload.data(), psz, g, 102);
                    std::size_t off = 0;
                    for (std::size_t k = 0; k < hsz; k += 7)
                    {
                        const atpair_t IJ{static_cast<atom_t>(headers[k]),
                                          static_cast<atom_t>(headers[k + 1])};
                        const Vector3_Order<int> R{static_cast<int>(headers[k + 2]),
                                                   static_cast<int>(headers[k + 3]),
                                                   static_cast<int>(headers[k + 4])};
                        const int nr = static_cast<int>(headers[k + 5]);
                        const int nc = static_cast<int>(headers[k + 6]);
                        const std::size_t ncplx = std::size_t(nr) * nc;
                        const auto *src = reinterpret_cast<const std::complex<double> *>(payload.data() + off);
                        off += ncplx * 2;
                        auto &rmap = dst_w[IJ];
                        auto rit = rmap.find(R);
                        if (rit == rmap.end())
                        {
                            Matz m(nr, nc, MAJOR::ROW);
                            std::memcpy(m.ptr(), src, ncplx * sizeof(std::complex<double>));
                            rmap.emplace(R, std::move(m));
                        }
                        else
                        {
                            auto *dst = rit->second.ptr();
                            for (std::size_t i = 0; i < ncplx; ++i) dst[i] += src[i];
                        }
                    }
                }
            }
        }
    }
    if (group_id != 0) sigc_is_f_IJ_R.clear();
}

struct TauFreqGroupContext
{
    int n_groups = 1;
    int group_id = 0;
    int sub_rank = 0;
    int sub_size = 1;
    MPI_Comm sub_comm = MPI_COMM_NULL;
    MPI_Comm inter_comm = MPI_COMM_NULL;
    MpiCommHandler sub_comm_h;
    BlacsCtxtHandler sub_blacs_h;
    ArrayDesc sub_desc_abf_shrink;

    RealRiTensorMap sub_Cs;
    atpair_k_cplx_mat_t sub_coul_eps;
    atpair_k_cplx_mat_t sub_coul_wc;
    bool same_coul_eps_wc = false;

    int n_aos = 0;
    int n_states = 0;
    int n_spins = 0;
    bool wfc_is_real = true;
    // Column-major n_aos x n_states per spin (Gamma point)
    std::vector<std::vector<double>> wfc_re;
    std::vector<std::vector<double>> wfc_im;

    ~TauFreqGroupContext()
    {
        // Destroy BLACS/DDLA handle BEFORE freeing underlying MPI_Comm.
        if (sub_blacs_h.is_initialized()) sub_blacs_h.exit();
        if (sub_comm != MPI_COMM_NULL)
        {
            MPI_Comm_free(&sub_comm);
            sub_comm = MPI_COMM_NULL;
        }
        if (inter_comm != MPI_COMM_NULL)
        {
            MPI_Comm_free(&inter_comm);
            inter_comm = MPI_COMM_NULL;
        }
    }

    void init(MPI_Comm global_comm, int requested_groups,
              int n_abf_shrink, bool use_gpu,
              const RealRiTensorMap &local_Cs,
              const atpair_k_cplx_mat_t &local_coul_eps,
              const atpair_k_cplx_mat_t &local_coul_wc,
              bool eps_wc_same,
              const Vector3_Order<double> &q0,
              const MeanField &mf,
              bool eigvec_k_distributed,
              const ArrayDesc *desc_wfc_kb)
    {
        int g_rank = 0, g_size = 1;
        MPI_Comm_rank(global_comm, &g_rank);
        MPI_Comm_size(global_comm, &g_size);
        n_groups = requested_groups;
        sub_size = g_size / n_groups;
        group_id = g_rank / sub_size;
        sub_rank = g_rank % sub_size;

        MPI_Comm_split(global_comm, group_id, sub_rank, &sub_comm);
        MPI_Comm_split(global_comm, sub_rank, group_id, &inter_comm);

        sub_comm_h.reset_comm(sub_comm, true);
        sub_blacs_h.reset_comm(sub_comm, true);
        sub_blacs_h.set_square_grid();
#ifdef LIBRPA_USE_DDLA
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
        if (use_gpu)
            sub_blacs_h.init_ddla_handle(ddla::DdlaBackend::GPU);
        else
            sub_blacs_h.init_ddla_handle(ddla::DdlaBackend::CPU);
#else
        (void)use_gpu;
        sub_blacs_h.init_ddla_handle(ddla::DdlaBackend::CPU);
#endif
#else
        (void)use_gpu;
#endif
        sub_desc_abf_shrink.reset_handler(sub_blacs_h);
        sub_desc_abf_shrink.init_1b1p(n_abf_shrink, n_abf_shrink, 0, 0);

        sub_Cs = allgather_ri_tensor_map_inter(inter_comm, local_Cs);
        same_coul_eps_wc = eps_wc_same;
        sub_coul_eps = allgather_coulomb_inter(inter_comm, local_coul_eps, q0);
        if (!same_coul_eps_wc)
            sub_coul_wc = allgather_coulomb_inter(inter_comm, local_coul_wc, q0);

        // Gather Gamma-point wavefunctions once on global_comm (column-major n_aos x n_states)
        n_aos = mf.get_n_aos();
        n_states = mf.get_n_bands();
        n_spins = mf.get_n_spins();
        const std::size_t nw = std::size_t(n_aos) * n_states;
        wfc_re.assign(n_spins, std::vector<double>(nw, 0.0));
        wfc_im.assign(n_spins, std::vector<double>(nw, 0.0));
        double max_im = 0.0;

        for (int ispin = 0; ispin < n_spins; ++ispin)
        {
            if (eigvec_k_distributed && desc_wfc_kb != nullptr)
            {
                const auto *w = mf.find_wfc(ispin, 0, 0);
                if (w != nullptr && desc_wfc_kb->m_loc() > 0 && desc_wfc_kb->n_loc() > 0)
                {
                    const int ml = desc_wfc_kb->m_loc();
                    const int nl = desc_wfc_kb->n_loc();
                    for (int jloc = 0; jloc < nl; ++jloc)
                    {
                        const int jg = desc_wfc_kb->indx_l2g_c(jloc);
                        if (jg < 0 || jg >= n_states) continue;
                        for (int iloc = 0; iloc < ml; ++iloc)
                        {
                            const int ig = desc_wfc_kb->indx_l2g_r(iloc);
                            if (ig < 0 || ig >= n_aos) continue;
                            const auto &val = w->c[std::size_t(iloc) + std::size_t(jloc) * ml];
                            wfc_re[ispin][std::size_t(ig) + std::size_t(jg) * n_aos] = val.real();
                            wfc_im[ispin][std::size_t(ig) + std::size_t(jg) * n_aos] = val.imag();
                        }
                    }
                }
                if (nw > 0)
                {
                    MPI_Allreduce(MPI_IN_PLACE, wfc_re[ispin].data(), static_cast<int>(nw),
                                  MPI_DOUBLE, MPI_SUM, global_comm);
                    MPI_Allreduce(MPI_IN_PLACE, wfc_im[ispin].data(), static_cast<int>(nw),
                                  MPI_DOUBLE, MPI_SUM, global_comm);
                }
            }
            else
            {
                const auto &w = mf.get_eigenvectors().at(ispin).at(0).at(0);
                // Serial ComplexMatrix is row-major n_states x n_aos == col-major n_aos x n_states.
                for (std::size_t idx = 0; idx < nw; ++idx)
                {
                    wfc_re[ispin][idx] = w.c[idx].real();
                    wfc_im[ispin][idx] = w.c[idx].imag();
                }
            }
            for (std::size_t idx = 0; idx < nw; ++idx)
                max_im = std::max(max_im, std::abs(wfc_im[ispin][idx]));
        }
        wfc_is_real = (max_im <= 1e-13);
        if (wfc_is_real) wfc_im.clear();
    }

    const atpair_k_cplx_mat_t &coul_wc_ref() const
    {
        return same_coul_eps_wc ? sub_coul_eps : sub_coul_wc;
    }

    RealRiTensorMap build_gamma_gf_local_real(const MeanField &mf, int ispin, double tau,
                                              const std::vector<bool> &band_mask,
                                              const AtomicBasis &atbasis_wfc) const
    {
        const double scale_spin = 0.5 * mf.get_n_spins() * mf.get_n_spinor();
        std::vector<double> scales(n_states, 0.0);
        for (int ib = 0; ib < n_states; ++ib)
        {
            const double wg_occ = mf.get_weight()[ispin](0, ib) * scale_spin;
            double wg_empty = 1.0 - wg_occ;
            if (wg_empty < 0.0) wg_empty = 0.0;
            const double prefac = (tau > 0.0) ? wg_empty : wg_occ;
            double ex = -tau * (mf.get_eigenvals()[ispin](0, ib) - mf.get_efermi());
            if (ex > 0.0) ex = 0.0;
            scales[ib] = (!band_mask.empty() && !band_mask[ib]) ? 0.0 : std::exp(ex) * prefac;
        }

        const double sign = (tau > 0.0) ? 1.0 : -1.0;
        const std::size_t nw = std::size_t(n_aos) * n_states;
        std::vector<double> w_scaled(nw);
        const double *wr = wfc_re[ispin].data();
#pragma omp parallel for schedule(static) if(n_states >= 32)
        for (int ib = 0; ib < n_states; ++ib)
        {
            const double sc = scales[ib];
            const double *src = wr + std::size_t(ib) * n_aos;
            double *dst = w_scaled.data() + std::size_t(ib) * n_aos;
            for (int iao = 0; iao < n_aos; ++iao) dst[iao] = src[iao] * sc;
        }

        std::vector<double> gf_mat(std::size_t(n_aos) * n_aos, 0.0);
        LapackConnector::gemm_f('N', 'T', n_aos, n_aos, n_states,
                                sign, w_scaled.data(), n_aos,
                                wr, n_aos, 0.0, gf_mat.data(), n_aos);
        if (!wfc_is_real)
        {
            const double *wi = wfc_im[ispin].data();
#pragma omp parallel for schedule(static) if(n_states >= 32)
            for (int ib = 0; ib < n_states; ++ib)
            {
                const double sc = scales[ib];
                const double *src = wi + std::size_t(ib) * n_aos;
                double *dst = w_scaled.data() + std::size_t(ib) * n_aos;
                for (int iao = 0; iao < n_aos; ++iao) dst[iao] = src[iao] * sc;
            }
            LapackConnector::gemm_f('N', 'T', n_aos, n_aos, n_states,
                                    sign, w_scaled.data(), n_aos,
                                    wi, n_aos, 1.0, gf_mat.data(), n_aos);
        }

        RealRiTensorMap out;
        const int natom = as_int(atbasis_wfc.n_atoms);
        const std::array<int, 3> R0{0, 0, 0};
        for (int I = sub_rank; I < natom; I += sub_size)
        {
            const std::size_t nI = atbasis_wfc.get_atom_nb(I);
            const std::size_t offI = atbasis_wfc.get_part_range()[I];
            auto &row_map = out[I];
            for (int J = 0; J < natom; ++J)
            {
                const std::size_t nJ = atbasis_wfc.get_atom_nb(J);
                const std::size_t offJ = atbasis_wfc.get_part_range()[J];
                auto data = std::make_shared<std::valarray<double>>(nI * nJ);
                double *dst = &((*data)[0]);
                for (std::size_t i = 0; i < nI; ++i)
                    for (std::size_t j = 0; j < nJ; ++j)
                        dst[i * nJ + j] = gf_mat[(offI + i) + (offJ + j) * n_aos];
                row_map[{J, R0}] = RI::Tensor<double>({nI, nJ}, std::move(data));
            }
        }
        return out;
    }
};

inline TauFreqGroupContext *&active_tau_group_slot()
{
    static TauFreqGroupContext *ptr = nullptr;
    return ptr;
}

inline const TauFreqGroupContext *active_tau_group()
{
    return active_tau_group_slot();
}

struct ScopedTauFreqGroup
{
    TauFreqGroupContext *prev = nullptr;
    explicit ScopedTauFreqGroup(TauFreqGroupContext *ctx)
    {
        prev = active_tau_group_slot();
        active_tau_group_slot() = ctx;
    }
    ~ScopedTauFreqGroup()
    {
        active_tau_group_slot() = prev;
    }
    ScopedTauFreqGroup(const ScopedTauFreqGroup &) = delete;
    ScopedTauFreqGroup &operator=(const ScopedTauFreqGroup &) = delete;
};
#endif

}  // namespace direct_2d
}  // namespace librpa_int
