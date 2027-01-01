#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../math/la_connector.h"
#include "abf_transform.h"

#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
#include <ddla/ddla_vector.h>
#endif

namespace librpa_int
{
// One q point distributed over the owning BLACS grid. U is small x large
// and mixes atoms. Supports persistent GPU caching of U and real-DGEMM fast
// path when U (e.g. Gamma point) and input matrices are purely real.
class DistributedAbfProjection
{
public:
    struct ColumnPanel
    {
        int col_begin = 0;
        int col_end = 0;
        int u_local_col_off = 0;
        int u_local_row_off = 0;
        ArrayDesc large_panel;
        ArrayDesc rect_panel;
    };

private:
    using Z = std::complex<double>;
    ArrayDesc large_, small_, rect_;
    std::size_t rect_size_ = 1, square_size_ = 1, small_size_ = 1;
    std::size_t max_panel_large_ = 1, max_panel_rect_ = 1;
    std::vector<ColumnPanel> panels_;
    // The tile of the last set_U and its key in the transformation.
    Matz local_u_;
    Matd local_u_real_mat_;
    const Matz *u_key_ = nullptr;
    const Matd *u_real_key_ = nullptr;
    const AbfTransform::SparseRealTile *sparse_u_ptr_ = nullptr;
    std::vector<Z> host_tmp_;
    std::vector<double> local_u_real_, host_tmp_real_, host_accum_;
    std::vector<double> host_u_panel_, host_sub_panel_;
    bool u_is_real_ = false;
    bool evict_u_between_phases_ = false;
    bool sparse_use_device_u_ = false;
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
    // U in the type of its values, the persistent small accumulator/input, and panel scratch.
    std::optional<ddla::vector<double>> device_u_, device_accum_, device_work_;

    // Room for n elements of T. A change of size loses the content.
    template <typename T>
    T *device_room(std::optional<ddla::vector<double>> &room, std::size_t n)
    {
        const std::size_t size = std::max<std::size_t>(1, n) * (sizeof(T) / sizeof(double));
        if (!room || room->size() != size) room.emplace(rect_.ddla_handle(), size);
        return reinterpret_cast<T *>(room->data());
    }

    template <typename T>
    void upload_u(const T *u)
    {
        LaConnector::copy_local(device_room<T>(device_u_, rect_size_), u, count(rect_), rect_);
        LaConnector::synchronize(rect_);
    }

    void ensure_device_u_real()
    {
        if (device_u_ || !u_is_real_) return;
        if (local_u_real_mat_.size() > 0)
        {
            upload_u(local_u_real_mat_.ptr());
            return;
        }
        if (sparse_u_ptr_ != nullptr && sparse_use_device_u_)
        {
            double *du = device_room<double>(device_u_, rect_size_);
            const int lld = std::max(1, rect_.lld());
            const int n_loc = rect_.n_loc();
            if (n_loc > 0 && rect_.m_loc() > 0)
            {
                // Stream sparse CSC -> GPU in <= 64 MiB host strips (zero persistent dense host U).
                constexpr std::size_t kStripDoubles = 64ULL * 1024ULL * 1024ULL / sizeof(double);
                const int strip_cols = std::max(
                    1, std::min(n_loc, static_cast<int>(kStripDoubles / static_cast<std::size_t>(lld))));
                std::vector<double> strip(static_cast<std::size_t>(lld) * strip_cols);
                for (int c0 = 0; c0 < n_loc; c0 += strip_cols)
                {
                    const int c1 = std::min(n_loc, c0 + strip_cols);
                    sparse_u_ptr_->materialize_col_range(c0, c1, strip.data(), lld);
                    LaConnector::copy_local(
                        du + static_cast<std::size_t>(c0) * lld, strip.data(),
                        static_cast<std::size_t>(c1 - c0) * lld, rect_);
                    if (c1 < n_loc) LaConnector::synchronize(rect_);
                }
            }
            LaConnector::synchronize(rect_);
        }
    }

    void evict_device_u_if_enabled()
    {
        if (evict_u_between_phases_ && device_u_ &&
            (local_u_real_mat_.size() > 0 || (sparse_u_ptr_ != nullptr && sparse_use_device_u_)))
        {
            device_u_.reset();
            LaConnector::synchronize(rect_);
        }
    }
#endif

    static double resolve_sparse_device_u_budget_bytes()
    {
        // Default 2560 MiB/card: materializes ephemeral GPU U from sparse host CSC for fast
        // 2-GEMM panels up through 1152BN@32n (~2.0 GiB/card), evicted after each tau phase.
        double mb = 2560.0;
        if (const char *env = std::getenv("LIBRPA_SPARSE_DEVICE_U_MB"))
        {
            const double req = std::atof(env);
            if (req <= 0.0) return 0.0;
            mb = req;
        }
        return mb * 1024.0 * 1024.0;
    }

    bool use_panel_streamed_sparse() const
    {
        if (sparse_u_ptr_ == nullptr) return false;
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (on_device() && sparse_use_device_u_) return false;
#endif
        return true;
    }

    static bool resolve_evict_device_u(std::size_t n_panels)
    {
        if (const char *env = std::getenv("LIBRPA_EVICT_DEVICE_U"))
            return std::atoi(env) != 0;
        // When column-panel streaming is active (large systems / fewer nodes), evict device U
        // between tau steps so LibGDLA cal_chi0s / cal_Sigmas get the full GPU VRAM headroom.
        return n_panels >= 2;
    }

    static std::size_t count(const ArrayDesc &d)
    {
        return std::size_t(d.m_loc()) * d.n_loc();
    }

    const double *host_u_real_ptr() const
    {
        return local_u_real_mat_.size() > 0 ? local_u_real_mat_.ptr() : local_u_real_.data();
    }

    static double resolve_panel_budget_bytes()
    {
        // Default 512 MiB/rank: keeps panels=1 on 72BN (434 MiB/rank) while streaming 4 panels
        // on 576BN-16n (434 MiB/rank) and 7-14 panels on 1152/2304BN+, cutting host/GPU spikes.
        double mb = 512.0;
        if (const char *env = std::getenv("LIBRPA_DIRECT_PANEL_MB"))
        {
            const double req = std::atof(env);
            if (req <= 0.0) return 0.0;
            mb = req;
        }
        return mb * 1024.0 * 1024.0;
    }

    void build_panels(int n_panels_req)
    {
        const int n = large_.n();
        const int m = small_.m();
        const int block = rect_.mb();
        // Align panel boundaries to both process rows and process columns so every panel
        // [col_begin, col_end) starts at (myprow=0, mypcol=0) for unit-offset DDLA pgemm.
        const int grid_lcm = std::lcm(std::max(1, rect_.nprows()), std::max(1, rect_.npcols()));
        const int stride = block * grid_lcm;
        const int n_strides = std::max(1, (n + stride - 1) / stride);
        const int n_panels = std::max(1, std::min(n_panels_req, n_strides));

        panels_.clear();
        panels_.reserve(static_cast<std::size_t>(n_panels));
        max_panel_large_ = 1;
        max_panel_rect_ = 1;
        for (int p = 0; p < n_panels; ++p)
        {
            const int s0 = (n_strides * p) / n_panels;
            const int s1 = (n_strides * (p + 1)) / n_panels;
            const int c0 = s0 * stride;
            const int c1 = std::min(n, s1 * stride);
            if (c0 >= c1) continue;
            ColumnPanel cp;
            cp.col_begin = c0;
            cp.col_end = c1;
            cp.u_local_col_off = (c0 / (block * std::max(1, rect_.npcols()))) * block;
            cp.u_local_row_off = (c0 / (block * std::max(1, rect_.nprows()))) * block;
            cp.large_panel = ArrayDesc(large_);
            cp.large_panel.init(n, c1 - c0, block, block, 0, 0);
            cp.rect_panel = ArrayDesc(rect_);
            cp.rect_panel.init(m, c1 - c0, block, block, 0, 0);
#ifdef LIBRPA_USE_DDLA
            if (rect_.ddla_handle())
            {
                cp.large_panel.set_ddla_handle(rect_.ddla_handle());
                cp.rect_panel.set_ddla_handle(rect_.ddla_handle());
            }
#endif
            max_panel_large_ = std::max(max_panel_large_, count(cp.large_panel));
            max_panel_rect_ = std::max(max_panel_rect_, count(cp.rect_panel));
            panels_.push_back(std::move(cp));
        }
    }

    void products(bool unfold, const Z *in, const Z *u, Z *tmp, Z *out) const
    {
        const int n = large_.m(), m = small_.m();
        if (unfold)
        {
            // U^H (Wc U)
            LaConnector::pgemm('N', 'N', m, n, m, Z(1), in, 1, 1, small_, u, 1, 1, rect_,
                               Z(0), tmp, 1, 1, rect_);
            LaConnector::pgemm('C', 'N', n, n, m, Z(1), u, 1, 1, rect_, tmp, 1, 1, rect_,
                               Z(0), out, 1, 1, large_);
        }
        else
        {
            // (U chi0) U^H
            LaConnector::pgemm('N', 'N', m, n, n, Z(1), u, 1, 1, rect_, in, 1, 1, large_,
                               Z(0), tmp, 1, 1, rect_);
            LaConnector::pgemm('N', 'C', m, m, n, Z(1), tmp, 1, 1, rect_, u, 1, 1, rect_,
                               Z(0), out, 1, 1, small_);
        }
    }

    void products_real(bool unfold, const double *in, const double *u, double *tmp, double *out) const
    {
        const int n = large_.m(), m = small_.m();
        if (unfold)
        {
            // U^T (Wc U)
            LaConnector::pgemm('N', 'N', m, n, m, 1.0, in, 1, 1, small_, u, 1, 1, rect_,
                               0.0, tmp, 1, 1, rect_);
            LaConnector::pgemm('T', 'N', n, n, m, 1.0, u, 1, 1, rect_, tmp, 1, 1, rect_,
                               0.0, out, 1, 1, large_);
        }
        else
        {
            // (U chi0) U^T
            LaConnector::pgemm('N', 'N', m, n, n, 1.0, u, 1, 1, rect_, in, 1, 1, large_,
                               0.0, tmp, 1, 1, rect_);
            LaConnector::pgemm('N', 'T', m, m, n, 1.0, tmp, 1, 1, rect_, u, 1, 1, rect_,
                               0.0, out, 1, 1, small_);
        }
    }

public:
    DistributedAbfProjection(const BlacsCtxtHandler &grid, int n, int m, bool request_gpu)
        : large_(grid), small_(grid), rect_(AbfTransform(grid, m, n).desc)
    {
        // All three DDLA descriptors must agree along each contracted axis.
        const int block = rect_.mb();
        small_.init(m, m, block, block, 0, 0);
        large_.init(n, n, block, block, 0, 0);
        rect_size_ = std::max<std::size_t>(1, count(rect_));
        small_size_ = std::max<std::size_t>(1, count(small_));
        square_size_ = std::max({std::size_t(1), count(large_), small_size_});
        int n_panels_init = 1;
        const double budget_bytes = resolve_panel_budget_bytes();
        if (budget_bytes > 0.0)
        {
            double local_bytes = static_cast<double>(count(large_)) * sizeof(double);
            MPI_Allreduce(MPI_IN_PLACE, &local_bytes, 1, MPI_DOUBLE, MPI_MAX, rect_.comm());
            n_panels_init = std::max(1, static_cast<int>(std::ceil(local_bytes / budget_bytes)));
        }
        build_panels(n_panels_init);
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (request_gpu)
        {
            auto h = grid.ddla_handle;
            int ready = 0;
            if (h && ddla::ddlaGetBackend(h) == ddla::DdlaBackend::GPU)
            {
                ddla::DDLA_CHECK(ddla::ddlaSetDevice(h));
                try
                {
                    // Probe the real panel-streamed working set so large systems do not falsely
                    // fall back to CPU because of an unpaneled complex probe.
                    const std::size_t probe_doubles =
                        rect_size_ + small_size_ +
                        std::max(small_size_, max_panel_large_ + max_panel_rect_);
                    device_work_.emplace(h, probe_doubles);
                    ready = 1;
                }
                catch (const std::exception &e)
                {
                    global::ofs_myid << "DDLA ABF workspace unavailable: " << e.what() << "\n";
                }
            }
            grid.comm_h().allreduce(MPI_IN_PLACE, &ready, 1, MPI_MIN);
            if (ready)
            {
                for (auto d : {&large_, &small_, &rect_}) d->set_ddla_handle(h);
                for (auto &cp : panels_)
                {
                    cp.large_panel.set_ddla_handle(h);
                    cp.rect_panel.set_ddla_handle(h);
                }
                release_workspace();
                return;
            }
            device_work_.reset();
        }
#else
        (void)request_gpu;
#endif
        host_tmp_.resize(rect_size_);
    }

    const ArrayDesc &large() const { return large_; }
    const ArrayDesc &small() const { return small_; }
    const std::vector<ColumnPanel> &panels() const { return panels_; }
    std::vector<std::pair<int, int>> panel_ranges() const
    {
        std::vector<std::pair<int, int>> ranges;
        ranges.reserve(panels_.size());
        for (const auto &cp : panels_) ranges.emplace_back(cp.col_begin, cp.col_end);
        return ranges;
    }
    void set_panel_count(int n_panels) { build_panels(n_panels); }
    bool on_device() const { return host_tmp_.empty(); }
    bool u_is_real() const { return u_is_real_; }
    bool u_is_sparse() const { return sparse_u_ptr_ != nullptr; }
    bool u_device_ephemeral() const { return sparse_u_ptr_ != nullptr && sparse_use_device_u_; }

    // Collective on the grid of u, which can be larger than the grid of this object.
    void set_U(const AbfTransform &u, const Vector3_Order<double> &q)
    {
        if (u.has_sparse_real(q) && rect_.ictxt() == u.desc.ictxt() &&
            rect_.mb() == u.desc.mb() && rect_.nb() == u.desc.nb())
        {
            local_u_ = Matz();
            local_u_real_mat_ = Matd();
            u_key_ = nullptr;
            u_real_key_ = nullptr;
            std::vector<double>().swap(local_u_real_);
            sparse_u_ptr_ = &u.sparse_real_tiles.at(q);
            u_is_real_ = true;
            sparse_use_device_u_ = false;
            evict_u_between_phases_ = false;
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
            device_u_.reset();
            if (on_device())
            {
                const double budget = resolve_sparse_device_u_budget_bytes();
                if (budget > 0.0)
                {
                    double max_rect_bytes = static_cast<double>(rect_size_) * sizeof(double);
                    MPI_Allreduce(MPI_IN_PLACE, &max_rect_bytes, 1, MPI_DOUBLE, MPI_MAX, rect_.comm());
                    if (max_rect_bytes <= budget)
                    {
                        sparse_use_device_u_ = true;
                        evict_u_between_phases_ =
                            resolve_evict_device_u(std::max<std::size_t>(2, panels_.size()));
                    }
                }
            }
#endif
            return;
        }
        sparse_u_ptr_ = nullptr;
        sparse_use_device_u_ = false;
        if (u.has_real(q))
        {
            local_u_ = Matz();
            u_key_ = nullptr;
            std::vector<double>().swap(local_u_real_);
            local_u_real_mat_ = u.on_real(rect_, q);
            u_real_key_ = &u.real_tiles.at(q);
            u_is_real_ = true;
            if (!on_device()) host_tmp_real_.resize(rect_size_);
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
            if (on_device())
            {
                const bool zero_copy_shared = (local_u_real_mat_.ptr() == u.real_tiles.at(q).ptr());
                evict_u_between_phases_ =
                    zero_copy_shared && resolve_evict_device_u(panels_.size());
                if (evict_u_between_phases_)
                {
                    // Keep the zero-copy shared host handle and defer GPU upload until needed.
                    device_u_.reset();
                }
                else
                {
                    upload_u(local_u_real_mat_.ptr());
                    local_u_real_mat_ = Matd();
                }
            }
#endif
            return;
        }

        local_u_real_mat_ = Matd();
        u_real_key_ = nullptr;
        local_u_ = u.on(rect_, q);
        u_key_ = &u.tiles.at(q);
        const Z *values = local_u_.ptr();
        const std::size_t size = local_u_.size();
        double max_imag = 0.0;
#pragma omp parallel for schedule(static) reduction(max:max_imag) if(size >= 65536)
        for (std::size_t k = 0; k < size; ++k)
            max_imag = std::max(max_imag, std::abs(values[k].imag()));
        MPI_Allreduce(MPI_IN_PLACE, &max_imag, 1, MPI_DOUBLE, MPI_MAX, rect_.comm());
        u_is_real_ = (max_imag <= 1e-14);

        if (u_is_real_)
        {
            local_u_real_.resize(rect_size_);
#pragma omp parallel for schedule(static) if(size >= 65536)
            for (std::size_t k = 0; k < size; ++k) local_u_real_[k] = values[k].real();
            if (!on_device()) host_tmp_real_.resize(rect_size_);
        }
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (on_device())
        {
            if (u_is_real_)
            {
                upload_u(local_u_real_.data());
                std::vector<double>().swap(local_u_real_);
            }
            else
                upload_u(std::as_const(local_u_).ptr());
        }
#endif
    }

    void apply_cached(const Z *in, Z *out, bool unfold)
    {
        if (u_key_ == nullptr) throw std::logic_error("set_U with complex tiles must be called before apply_cached");
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (on_device())
        {
            // If set_U uploaded real U, ensure complex du is uploaded
            if (u_is_real_)
            {
                upload_u(std::as_const(local_u_).ptr());
                u_is_real_ = false;
            }
            auto *du = reinterpret_cast<Z *>(device_u_->data());
            auto *tmp = device_room<Z>(device_work_, rect_size_ + square_size_);
            auto *io = tmp + rect_size_;
            LaConnector::copy_local(io, in, count(unfold ? small_ : large_), rect_);
            products(unfold, io, du, tmp, io);
            LaConnector::copy_local(out, io, count(unfold ? large_ : small_), rect_);
            LaConnector::synchronize(rect_);
            return;
        }
#endif
        products(unfold, in, local_u_.ptr(), host_tmp_.data(), out);
    }

    void apply_real_cached(const double *in, double *out, bool unfold)
    {
        if ((u_key_ == nullptr && u_real_key_ == nullptr && sparse_u_ptr_ == nullptr) || !u_is_real_)
            throw std::logic_error("apply_real_cached requires cached real U");
        if (use_panel_streamed_sparse())
        {
            if (local_u_real_.size() < rect_size_) local_u_real_.resize(rect_size_);
            sparse_u_ptr_->materialize_full(local_u_real_.data(), std::max(1, rect_.lld()));
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
            if (on_device())
            {
                upload_u(local_u_real_.data());
                std::vector<double>().swap(local_u_real_);
                auto *du = device_u_->data();
                auto *tmp = device_room<double>(device_work_, rect_size_ + square_size_);
                auto *io = tmp + rect_size_;
                LaConnector::copy_local(io, in, count(unfold ? small_ : large_), rect_);
                products_real(unfold, io, du, tmp, io);
                LaConnector::copy_local(out, io, count(unfold ? large_ : small_), rect_);
                LaConnector::synchronize(rect_);
                device_u_.reset();
                return;
            }
#endif
            if (host_tmp_real_.size() < rect_size_) host_tmp_real_.resize(rect_size_);
            products_real(unfold, in, local_u_real_.data(), host_tmp_real_.data(), out);
            std::vector<double>().swap(local_u_real_);
            return;
        }
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (on_device())
        {
            ensure_device_u_real();
            auto *du = device_u_->data();
            auto *tmp = device_room<double>(device_work_, rect_size_ + square_size_);
            auto *io = tmp + rect_size_;
            LaConnector::copy_local(io, in, count(unfold ? small_ : large_), rect_);
            products_real(unfold, io, du, tmp, io);
            LaConnector::copy_local(out, io, count(unfold ? large_ : small_), rect_);
            LaConnector::synchronize(rect_);
            return;
        }
#endif
        products_real(unfold, in, host_u_real_ptr(), host_tmp_real_.data(), out);
    }

    // Streamed real shrink: out = sum_p (U P_p) U_p^T where P_p holds columns [col_begin, col_end).
    void begin_real_shrink()
    {
        if ((u_key_ == nullptr && u_real_key_ == nullptr && sparse_u_ptr_ == nullptr) || !u_is_real_)
            throw std::logic_error("begin_real_shrink requires cached real U");
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (on_device())
        {
            if (!use_panel_streamed_sparse()) ensure_device_u_real();
            device_room<double>(device_accum_, small_size_);
            return;
        }
#endif
        host_accum_.assign(small_size_, 0.0);
    }

    void accumulate_real_shrink_panel(int panel_idx, const double *panel_in)
    {
        const auto &cp = panels_.at(static_cast<std::size_t>(panel_idx));
        const int n = large_.m();
        const int m = small_.m();
        const int ncols = cp.col_end - cp.col_begin;
        const double beta = panel_idx == 0 ? 0.0 : 1.0;
        if (use_panel_streamed_sparse())
        {
            const int block = rect_.mb();
            const int np = static_cast<int>(panels_.size());
            const int p_lld = std::max(1, cp.large_panel.lld());
            const int p_nloc = cp.large_panel.n_loc();
            std::size_t max_sub_large = 1;
            for (int q = 0; q < np; ++q)
            {
                const int k_q = panels_[q].col_end - panels_[q].col_begin;
                ArrayDesc sub(large_);
                sub.init(k_q, ncols, block, block, 0, 0);
                max_sub_large = std::max(max_sub_large, count(sub));
            }
            if (host_u_panel_.size() < max_panel_rect_) host_u_panel_.resize(max_panel_rect_);
            if (host_sub_panel_.size() < max_sub_large) host_sub_panel_.resize(max_sub_large);

            auto extract_rows = [&](const ColumnPanel &cq, const ArrayDesc &sub_desc) {
                const int sub_mloc = sub_desc.m_loc();
                const int sub_lld = std::max(1, sub_desc.lld());
                if (sub_mloc <= 0 || p_nloc <= 0) return;
                const int r_off = cq.u_local_row_off;
#pragma omp parallel for schedule(static) if(std::size_t(sub_mloc) * p_nloc >= 32768)
                for (int lc = 0; lc < p_nloc; ++lc)
                {
                    std::copy_n(panel_in + std::size_t(lc) * p_lld + r_off, sub_mloc,
                                host_sub_panel_.data() + std::size_t(lc) * sub_lld);
                }
            };

#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
            if (on_device())
            {
                double *accum = device_accum_->data();
                double *work = device_room<double>(device_work_,
                                                   2 * max_panel_rect_ + max_sub_large);
                double *d_tmp = work;
                double *d_u_panel = work + max_panel_rect_;
                double *d_sub_panel = d_u_panel + max_panel_rect_;
                int cached_q = -1;
                // Visit q = panel_idx last so d_u_panel holds U_{panel_idx} for the trailing pgemm.
                for (int step = 0; step < np; ++step)
                {
                    const int q = (panel_idx + 1 + step) % np;
                    const auto &cq = panels_[q];
                    const int k_q = cq.col_end - cq.col_begin;
                    ArrayDesc sub_desc(large_);
                    sub_desc.init(k_q, ncols, block, block, 0, 0);
                    sub_desc.set_ddla_handle(rect_.ddla_handle());
                    sparse_u_ptr_->materialize_col_range(
                        cq.u_local_col_off, cq.u_local_col_off + cq.rect_panel.n_loc(),
                        host_u_panel_.data(), std::max(1, cq.rect_panel.lld()));
                    extract_rows(cq, sub_desc);
                    LaConnector::copy_local(d_u_panel, host_u_panel_.data(), count(cq.rect_panel),
                                            cq.rect_panel);
                    LaConnector::copy_local(d_sub_panel, host_sub_panel_.data(), count(sub_desc),
                                            sub_desc);
                    LaConnector::pgemm('N', 'N', m, ncols, k_q, 1.0, d_u_panel, 1, 1, cq.rect_panel,
                                       d_sub_panel, 1, 1, sub_desc, step == 0 ? 0.0 : 1.0,
                                       d_tmp, 1, 1, cp.rect_panel);
                    cached_q = q;
                }
                if (cached_q != panel_idx)
                {
                    sparse_u_ptr_->materialize_col_range(
                        cp.u_local_col_off, cp.u_local_col_off + cp.rect_panel.n_loc(),
                        host_u_panel_.data(), std::max(1, cp.rect_panel.lld()));
                    LaConnector::copy_local(d_u_panel, host_u_panel_.data(), count(cp.rect_panel),
                                            cp.rect_panel);
                }
                LaConnector::pgemm('N', 'T', m, m, ncols, 1.0, d_tmp, 1, 1, cp.rect_panel,
                                   d_u_panel, 1, 1, cp.rect_panel, beta, accum, 1, 1, small_);
                return;
            }
#endif
            if (host_tmp_real_.size() < max_panel_rect_) host_tmp_real_.resize(max_panel_rect_);
            int cached_q = -1;
            for (int step = 0; step < np; ++step)
            {
                const int q = (panel_idx + 1 + step) % np;
                const auto &cq = panels_[q];
                const int k_q = cq.col_end - cq.col_begin;
                ArrayDesc sub_desc(large_);
                sub_desc.init(k_q, ncols, block, block, 0, 0);
                sparse_u_ptr_->materialize_col_range(
                    cq.u_local_col_off, cq.u_local_col_off + cq.rect_panel.n_loc(),
                    host_u_panel_.data(), std::max(1, cq.rect_panel.lld()));
                extract_rows(cq, sub_desc);
                LaConnector::pgemm('N', 'N', m, ncols, k_q, 1.0, host_u_panel_.data(), 1, 1,
                                   cq.rect_panel, host_sub_panel_.data(), 1, 1, sub_desc,
                                   step == 0 ? 0.0 : 1.0, host_tmp_real_.data(), 1, 1, cp.rect_panel);
                cached_q = q;
            }
            if (cached_q != panel_idx)
            {
                sparse_u_ptr_->materialize_col_range(
                    cp.u_local_col_off, cp.u_local_col_off + cp.rect_panel.n_loc(),
                    host_u_panel_.data(), std::max(1, cp.rect_panel.lld()));
            }
            LaConnector::pgemm('N', 'T', m, m, ncols, 1.0, host_tmp_real_.data(), 1, 1,
                               cp.rect_panel, host_u_panel_.data(), 1, 1, cp.rect_panel,
                               beta, host_accum_.data(), 1, 1, small_);
            return;
        }
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (on_device())
        {
            double *du = device_u_->data();
            double *accum = device_accum_->data();
            double *work = device_room<double>(device_work_, max_panel_large_ + max_panel_rect_);
            double *d_panel = work;
            double *d_tmp = work + max_panel_large_;
            LaConnector::copy_local(d_panel, panel_in, count(cp.large_panel), cp.large_panel);
            LaConnector::pgemm('N', 'N', m, ncols, n, 1.0, du, 1, 1, rect_,
                               d_panel, 1, 1, cp.large_panel, 0.0, d_tmp, 1, 1, cp.rect_panel);
            const double *du_k = cp.rect_panel.n_loc() > 0
                                     ? du + std::size_t(cp.u_local_col_off) * rect_.lld()
                                     : du;
            LaConnector::pgemm('N', 'T', m, m, ncols, 1.0, d_tmp, 1, 1, cp.rect_panel,
                               du_k, 1, 1, cp.rect_panel, beta, accum, 1, 1, small_);
            return;
        }
#endif
        const double *hu = host_u_real_ptr();
        if (host_tmp_real_.size() < max_panel_rect_) host_tmp_real_.resize(max_panel_rect_);
        LaConnector::pgemm('N', 'N', m, ncols, n, 1.0, hu, 1, 1, rect_,
                           panel_in, 1, 1, cp.large_panel, 0.0, host_tmp_real_.data(), 1, 1,
                           cp.rect_panel);
        const double *hu_k = cp.rect_panel.n_loc() > 0
                                 ? hu + std::size_t(cp.u_local_col_off) * rect_.lld()
                                 : hu;
        LaConnector::pgemm('N', 'T', m, m, ncols, 1.0, host_tmp_real_.data(), 1, 1, cp.rect_panel,
                           hu_k, 1, 1, cp.rect_panel, beta, host_accum_.data(), 1, 1, small_);
    }

    void finish_real_shrink(double *small_out)
    {
        std::vector<double>().swap(host_u_panel_);
        std::vector<double>().swap(host_sub_panel_);
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (on_device())
        {
            LaConnector::copy_local(small_out, device_accum_->data(), count(small_), small_);
            LaConnector::synchronize(small_);
            device_accum_.reset();
            release_workspace();
            evict_device_u_if_enabled();
            return;
        }
#endif
        std::copy_n(host_accum_.data(), count(small_), small_out);
        std::vector<double>().swap(host_accum_);
    }

    // Streamed real unfold: panel_p = U^T (W_small U_p).
    void begin_real_unfold(const double *small_in)
    {
        if ((u_key_ == nullptr && u_real_key_ == nullptr && sparse_u_ptr_ == nullptr) || !u_is_real_)
            throw std::logic_error("begin_real_unfold requires cached real U");
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (on_device())
        {
            if (!use_panel_streamed_sparse()) ensure_device_u_real();
            double *d_small = device_room<double>(device_accum_, small_size_);
            LaConnector::copy_local(d_small, small_in, count(small_), small_);
            LaConnector::synchronize(small_);
            return;
        }
#endif
        host_accum_.assign(small_in, small_in + count(small_));
    }

    // Same as begin_real_unfold, reconstructing full symmetric W_small = upper + upper^T on backend.
    void begin_real_unfold_upper_half_diag(const double *upper_half_diag_in)
    {
        if ((u_key_ == nullptr && u_real_key_ == nullptr && sparse_u_ptr_ == nullptr) || !u_is_real_)
            throw std::logic_error("begin_real_unfold_upper_half_diag requires cached real U");
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (on_device())
        {
            if (!use_panel_streamed_sparse()) ensure_device_u_real();
            double *d_small = device_room<double>(device_accum_, small_size_);
            double *d_upper = device_room<double>(
                device_work_, std::max(small_size_, max_panel_large_ + max_panel_rect_));
            LaConnector::copy_local(d_upper, upper_half_diag_in, count(small_), small_);
            LaConnector::symmetrize_from_upper_half_diag(small_.m(), d_upper, d_small, small_);
            LaConnector::synchronize(small_);
            return;
        }
#endif
        host_accum_.resize(small_size_);
        LaConnector::symmetrize_from_upper_half_diag(small_.m(), upper_half_diag_in,
                                                     host_accum_.data(), small_);
    }

    void compute_real_unfold_panel(int panel_idx, double *panel_out)
    {
        if (use_panel_streamed_sparse())
        {
            compute_real_unfold_panel_upper(panel_idx, large_.m(), panel_out);
            return;
        }
        const auto &cp = panels_.at(static_cast<std::size_t>(panel_idx));
        const int n = large_.m();
        const int m = small_.m();
        const int ncols = cp.col_end - cp.col_begin;
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (on_device())
        {
            double *du = device_u_->data();
            double *d_small = device_accum_->data();
            double *work = device_room<double>(
                device_work_, std::max(small_size_, max_panel_large_ + max_panel_rect_));
            double *d_panel = work;
            double *d_tmp = work + max_panel_large_;
            const double *du_k = cp.rect_panel.n_loc() > 0
                                     ? du + std::size_t(cp.u_local_col_off) * rect_.lld()
                                     : du;
            LaConnector::pgemm('N', 'N', m, ncols, m, 1.0, d_small, 1, 1, small_,
                               du_k, 1, 1, cp.rect_panel, 0.0, d_tmp, 1, 1, cp.rect_panel);
            LaConnector::pgemm('T', 'N', n, ncols, m, 1.0, du, 1, 1, rect_,
                               d_tmp, 1, 1, cp.rect_panel, 0.0, d_panel, 1, 1, cp.large_panel);
            LaConnector::copy_local(panel_out, d_panel, count(cp.large_panel), cp.large_panel);
            LaConnector::synchronize(cp.large_panel);
            return;
        }
#endif
        const double *hu = host_u_real_ptr();
        if (host_tmp_real_.size() < max_panel_rect_) host_tmp_real_.resize(max_panel_rect_);
        const double *hu_k = cp.rect_panel.n_loc() > 0
                                 ? hu + std::size_t(cp.u_local_col_off) * rect_.lld()
                                 : hu;
        LaConnector::pgemm('N', 'N', m, ncols, m, 1.0, host_accum_.data(), 1, 1, small_,
                           hu_k, 1, 1, cp.rect_panel, 0.0, host_tmp_real_.data(), 1, 1,
                           cp.rect_panel);
        LaConnector::pgemm('T', 'N', n, ncols, m, 1.0, hu, 1, 1, rect_,
                           host_tmp_real_.data(), 1, 1, cp.rect_panel, 0.0, panel_out, 1, 1,
                           cp.large_panel);
    }

    ArrayDesc upper_unfold_desc(int panel_idx, int row_end) const
    {
        const auto &cp = panels_.at(static_cast<std::size_t>(panel_idx));
        const int n = large_.m();
        const int nrows = std::max(1, std::min(n, row_end));
        const int ncols = cp.col_end - cp.col_begin;
        ArrayDesc desc(large_);
        desc.init(nrows, ncols, large_.mb(), large_.nb(), 0, 0);
#ifdef LIBRPA_USE_DDLA
        if (rect_.ddla_handle()) desc.set_ddla_handle(rect_.ddla_handle());
#endif
        return desc;
    }

    // Streamed symmetric upper-triangle unfold: computes only rows [0, row_end) of U^T (W_small U_p).
    // Requires row_end >= cp.col_end (clamped to n). Uses zero-copy leading prefix of U.
    void compute_real_unfold_panel_upper(int panel_idx, int row_end, double *panel_out)
    {
        const auto &cp = panels_.at(static_cast<std::size_t>(panel_idx));
        const int n = large_.m();
        const int m = small_.m();
        const int nrows = std::max(1, std::min(n, row_end));
        const int ncols = cp.col_end - cp.col_begin;
        if (use_panel_streamed_sparse())
        {
            const int block = rect_.mb();
            const int np = static_cast<int>(panels_.size());
            ArrayDesc large_upper(large_);
            large_upper.init(nrows, ncols, block, block, 0, 0);
            const int out_lld = std::max(1, large_upper.lld());
            const int out_nloc = large_upper.n_loc();
            std::size_t max_sub_large = 1;
            std::vector<int> q_order;
            q_order.reserve(static_cast<std::size_t>(np));
            // Visit q = panel_idx first while U_{panel_idx} is already resident in buffer.
            if (cp.col_begin < nrows) q_order.push_back(panel_idx);
            for (int q = 0; q < np; ++q)
            {
                if (panels_[q].col_begin >= nrows) break;
                const int k_q = std::min(panels_[q].col_end, nrows) - panels_[q].col_begin;
                ArrayDesc sub(large_);
                sub.init(k_q, ncols, block, block, 0, 0);
                max_sub_large = std::max(max_sub_large, count(sub));
                if (q != panel_idx) q_order.push_back(q);
            }
            if (host_u_panel_.size() < max_panel_rect_) host_u_panel_.resize(max_panel_rect_);
            if (host_sub_panel_.size() < max_sub_large) host_sub_panel_.resize(max_sub_large);

            auto scatter_rows = [&](const ColumnPanel &cq, const ArrayDesc &sub_desc) {
                const int sub_mloc = sub_desc.m_loc();
                const int sub_lld = std::max(1, sub_desc.lld());
                if (sub_mloc <= 0 || out_nloc <= 0) return;
                const int r_off = cq.u_local_row_off;
#pragma omp parallel for schedule(static) if(std::size_t(sub_mloc) * out_nloc >= 32768)
                for (int lc = 0; lc < out_nloc; ++lc)
                {
                    std::copy_n(host_sub_panel_.data() + std::size_t(lc) * sub_lld, sub_mloc,
                                panel_out + std::size_t(lc) * out_lld + r_off);
                }
            };

#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
            if (on_device())
            {
                double *d_small = device_accum_->data();
                double *work = device_room<double>(
                    device_work_, std::max(small_size_, 2 * max_panel_rect_ + max_sub_large));
                double *d_tmp = work;
                double *d_u_panel = work + max_panel_rect_;
                double *d_sub_panel = d_u_panel + max_panel_rect_;
                sparse_u_ptr_->materialize_col_range(
                    cp.u_local_col_off, cp.u_local_col_off + cp.rect_panel.n_loc(),
                    host_u_panel_.data(), std::max(1, cp.rect_panel.lld()));
                LaConnector::copy_local(d_u_panel, host_u_panel_.data(), count(cp.rect_panel),
                                        cp.rect_panel);
                LaConnector::pgemm('N', 'N', m, ncols, m, 1.0, d_small, 1, 1, small_,
                                   d_u_panel, 1, 1, cp.rect_panel, 0.0, d_tmp, 1, 1, cp.rect_panel);
                int cached_q = panel_idx;
                for (int q : q_order)
                {
                    const auto &cq = panels_[q];
                    const int q_end = std::min(cq.col_end, nrows);
                    const int k_q = q_end - cq.col_begin;
                    ArrayDesc rect_q(rect_);
                    rect_q.init(m, k_q, block, block, 0, 0);
                    rect_q.set_ddla_handle(rect_.ddla_handle());
                    ArrayDesc sub_desc(large_);
                    sub_desc.init(k_q, ncols, block, block, 0, 0);
                    sub_desc.set_ddla_handle(rect_.ddla_handle());
                    if (cached_q != q || q_end != cq.col_end)
                    {
                        sparse_u_ptr_->materialize_col_range(
                            cq.u_local_col_off, cq.u_local_col_off + rect_q.n_loc(),
                            host_u_panel_.data(), std::max(1, rect_q.lld()));
                        LaConnector::copy_local(d_u_panel, host_u_panel_.data(), count(rect_q),
                                                rect_q);
                        cached_q = (q_end == cq.col_end) ? q : -1;
                    }
                    LaConnector::pgemm('T', 'N', k_q, ncols, m, 1.0, d_u_panel, 1, 1, rect_q,
                                       d_tmp, 1, 1, cp.rect_panel, 0.0, d_sub_panel, 1, 1,
                                       sub_desc);
                    LaConnector::copy_local(host_sub_panel_.data(), d_sub_panel, count(sub_desc),
                                            sub_desc);
                    LaConnector::synchronize(sub_desc);
                    scatter_rows(cq, sub_desc);
                }
                return;
            }
#endif
            if (host_tmp_real_.size() < max_panel_rect_) host_tmp_real_.resize(max_panel_rect_);
            sparse_u_ptr_->materialize_col_range(
                cp.u_local_col_off, cp.u_local_col_off + cp.rect_panel.n_loc(),
                host_u_panel_.data(), std::max(1, cp.rect_panel.lld()));
            LaConnector::pgemm('N', 'N', m, ncols, m, 1.0, host_accum_.data(), 1, 1, small_,
                               host_u_panel_.data(), 1, 1, cp.rect_panel, 0.0,
                               host_tmp_real_.data(), 1, 1, cp.rect_panel);
            int cached_q = panel_idx;
            for (int q : q_order)
            {
                const auto &cq = panels_[q];
                const int q_end = std::min(cq.col_end, nrows);
                const int k_q = q_end - cq.col_begin;
                ArrayDesc rect_q(rect_);
                rect_q.init(m, k_q, block, block, 0, 0);
                ArrayDesc sub_desc(large_);
                sub_desc.init(k_q, ncols, block, block, 0, 0);
                if (cached_q != q || q_end != cq.col_end)
                {
                    sparse_u_ptr_->materialize_col_range(
                        cq.u_local_col_off, cq.u_local_col_off + rect_q.n_loc(),
                        host_u_panel_.data(), std::max(1, rect_q.lld()));
                    cached_q = (q_end == cq.col_end) ? q : -1;
                }
                LaConnector::pgemm('T', 'N', k_q, ncols, m, 1.0, host_u_panel_.data(), 1, 1,
                                   rect_q, host_tmp_real_.data(), 1, 1, cp.rect_panel, 0.0,
                                   host_sub_panel_.data(), 1, 1, sub_desc);
                scatter_rows(cq, sub_desc);
            }
            return;
        }
        if (nrows >= n)
        {
            compute_real_unfold_panel(panel_idx, panel_out);
            return;
        }
        ArrayDesc rect_upper(rect_);
        rect_upper.init(m, nrows, rect_.mb(), rect_.nb(), 0, 0);
        ArrayDesc large_upper(large_);
        large_upper.init(nrows, ncols, large_.mb(), large_.nb(), 0, 0);
#ifdef LIBRPA_USE_DDLA
        if (rect_.ddla_handle())
        {
            rect_upper.set_ddla_handle(rect_.ddla_handle());
            large_upper.set_ddla_handle(rect_.ddla_handle());
        }
        if (on_device())
        {
            double *du = device_u_->data();
            double *d_small = device_accum_->data();
            double *work = device_room<double>(
                device_work_, std::max(small_size_, max_panel_large_ + max_panel_rect_));
            double *d_panel = work;
            double *d_tmp = work + max_panel_large_;
            const double *du_k = cp.rect_panel.n_loc() > 0
                                     ? du + std::size_t(cp.u_local_col_off) * rect_.lld()
                                     : du;
            LaConnector::pgemm('N', 'N', m, ncols, m, 1.0, d_small, 1, 1, small_,
                               du_k, 1, 1, cp.rect_panel, 0.0, d_tmp, 1, 1, cp.rect_panel);
            LaConnector::pgemm('T', 'N', nrows, ncols, m, 1.0, du, 1, 1, rect_upper,
                               d_tmp, 1, 1, cp.rect_panel, 0.0, d_panel, 1, 1, large_upper);
            LaConnector::copy_local(panel_out, d_panel, count(large_upper), large_upper);
            LaConnector::synchronize(large_upper);
            return;
        }
#endif
        const double *hu = host_u_real_ptr();
        if (host_tmp_real_.size() < max_panel_rect_) host_tmp_real_.resize(max_panel_rect_);
        const double *hu_k = cp.rect_panel.n_loc() > 0
                                 ? hu + std::size_t(cp.u_local_col_off) * rect_.lld()
                                 : hu;
        LaConnector::pgemm('N', 'N', m, ncols, m, 1.0, host_accum_.data(), 1, 1, small_,
                           hu_k, 1, 1, cp.rect_panel, 0.0, host_tmp_real_.data(), 1, 1,
                           cp.rect_panel);
        LaConnector::pgemm('T', 'N', nrows, ncols, m, 1.0, hu, 1, 1, rect_upper,
                           host_tmp_real_.data(), 1, 1, cp.rect_panel, 0.0, panel_out, 1, 1,
                           large_upper);
    }

    void end_real_unfold()
    {
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        device_accum_.reset();
#endif
        std::vector<double>().swap(host_accum_);
        std::vector<double>().swap(host_u_panel_);
        std::vector<double>().swap(host_sub_panel_);
        release_workspace();
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        evict_device_u_if_enabled();
#endif
    }

    //! Free the device matrices that only the products need. U stays on the device.
    void release_workspace()
    {
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        device_work_.reset();
        // The DDLA pool returns free blocks to the device only when the queue is synchronized.
        // Without it a smaller matrix would take over the whole block.
        LaConnector::synchronize(rect_);
#endif
    }

    void apply(const AbfTransform &u, const Vector3_Order<double> &q, const Z *in, Z *out,
               bool unfold)
    {
        if (u.tiles.count(q))
        {
            if (u_key_ != &u.tiles.at(q)) set_U(u, q);
            apply_cached(in, out, unfold);
            return;
        }
        // Fallback when U(q) was loaded directly as real/sparse real.
        Matz dense_u = u.on(rect_, q);
        if (on_device())
        {
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
            upload_u(std::as_const(dense_u).ptr());
            u_is_real_ = false;
            auto *du = reinterpret_cast<Z *>(device_u_->data());
            auto *tmp = device_room<Z>(device_work_, rect_size_ + square_size_);
            auto *io = tmp + rect_size_;
            LaConnector::copy_local(io, in, count(unfold ? small_ : large_), rect_);
            products(unfold, io, du, tmp, io);
            LaConnector::copy_local(out, io, count(unfold ? large_ : small_), rect_);
            LaConnector::synchronize(rect_);
            if (u.has_sparse_real(q)) device_u_.reset();
            return;
#endif
        }
        products(unfold, in, dense_u.ptr(), host_tmp_.data(), out);
    }
};
}  // namespace librpa_int
