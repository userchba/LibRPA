#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <optional>
#include <stdexcept>
#include <vector>

#include "../math/complexmatrix.h"
#include "../math/la_connector.h"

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
    using Z = std::complex<double>;
    const ComplexMatrix *fixed_u_ = nullptr;
    ArrayDesc large_, small_, rect_;
    std::vector<Z> local_u_, host_tmp_;
    std::vector<double> local_u_real_, host_tmp_real_;
    bool u_cached_ = false;
    bool u_is_real_ = false;
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
    std::optional<ddla::vector<Z>> device_;
    std::optional<ddla::vector<double>> device_real_;
#endif

    static std::size_t count(const ArrayDesc &d)
    {
        return std::size_t(d.m_loc()) * d.n_loc();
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
    DistributedAbfProjection(const BlacsCtxtHandler &grid, int n, int m, bool request_gpu, const ComplexMatrix *fixed_u = nullptr)
        : fixed_u_(fixed_u), large_(grid), small_(grid), rect_(grid)
    {
        // All three DDLA descriptors must agree along each contracted axis.
        small_.init_square_blk_capped(m, m, 2048, 0, 0);
        const int block = small_.mb();
        large_.init(n, n, block, block, 0, 0);
        rect_.init(m, n, block, block, 0, 0);
        const auto rect_size = std::max<std::size_t>(1, count(rect_));
        local_u_.resize(rect_size);
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (request_gpu)
        {
            auto h = grid.ddla_handle;
            if (h && ddla::ddlaGetBackend(h) == ddla::DdlaBackend::GPU)
            {
                ddla::DDLA_CHECK(ddla::ddlaSetDevice(h));
                const auto square = std::max({std::size_t(1), count(large_), count(small_)});
                try
                {
                    device_.emplace(h, 2 * rect_size + square);
                }
                catch (const std::exception &e)
                {
                    global::ofs_myid << "DDLA ABF workspace unavailable: " << e.what() << "\n";
                }
            }
            int ready = device_.has_value();
            grid.comm_h().allreduce(MPI_IN_PLACE, &ready, 1, MPI_MIN);
            if (ready)
            {
                for (auto d : {&large_, &small_, &rect_}) d->set_ddla_handle(h);
                return;
            }
            device_.reset();
        }
#else
        (void)request_gpu;
#endif
        host_tmp_.resize(rect_size);
    }

    const ArrayDesc &large() const { return large_; }
    const ArrayDesc &small() const { return small_; }
    bool on_device() const { return host_tmp_.empty(); }
    bool u_is_real() const { return u_is_real_; }

    void set_U(const ComplexMatrix &u)
    {
        if (u.nr != rect_.m() || u.nc != rect_.n())
            throw std::invalid_argument("ABF projection requires a small-by-large transformation");
        const int m_loc = rect_.m_loc();
        const int n_loc = rect_.n_loc();
        const std::size_t lld = rect_.lld();
        double max_imag_local = 0.0;
#pragma omp parallel for schedule(static) reduction(max:max_imag_local) if(std::size_t(m_loc) * n_loc >= 65536)
        for (int j = 0; j < n_loc; ++j)
        {
            const int gc = rect_.indx_l2g_c(j);
            Z *col_ptr = local_u_.data() + std::size_t(j) * lld;
            for (int i = 0; i < m_loc; ++i)
            {
                const Z val = u(rect_.indx_l2g_r(i), gc);
                col_ptr[i] = val;
                const double ai = std::abs(val.imag());
                if (ai > max_imag_local) max_imag_local = ai;
            }
        }
        double max_imag_global = 0.0;
        MPI_Allreduce(&max_imag_local, &max_imag_global, 1, MPI_DOUBLE, MPI_MAX, rect_.comm());
        u_is_real_ = (max_imag_global <= 1e-14);

        if (u_is_real_)
        {
            local_u_real_.resize(local_u_.size());
#pragma omp parallel for schedule(static) if(local_u_.size() >= 65536)
            for (std::size_t k = 0; k < local_u_.size(); ++k)
                local_u_real_[k] = local_u_[k].real();
            if (!on_device()) host_tmp_real_.resize(local_u_real_.size());
        }
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (device_)
        {
            if (u_is_real_)
            {
                // Reuse the same raw device allocation (complex has 2x double capacity)
                auto *du_r = reinterpret_cast<double *>(device_->data());
                LaConnector::copy_local(du_r, local_u_real_.data(), count(rect_), rect_);
                LaConnector::synchronize(rect_);
            }
            else
            {
                LaConnector::copy_local(device_->data(), local_u_.data(), count(rect_), rect_);
                LaConnector::synchronize(rect_);
            }
        }
#endif
        u_cached_ = true;
    }

    void apply_cached(const Z *in, Z *out, bool unfold)
    {
        if (!u_cached_) throw std::logic_error("set_U must be called before apply_cached");
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (device_)
        {
            // If set_U uploaded real U, ensure complex du is uploaded
            if (u_is_real_)
            {
                LaConnector::copy_local(device_->data(), local_u_.data(), count(rect_), rect_);
                u_is_real_ = false;
            }
            auto du = device_->data();
            auto tmp = du + local_u_.size();
            auto io = tmp + local_u_.size();
            LaConnector::copy_local(io, in, count(unfold ? small_ : large_), rect_);
            products(unfold, io, du, tmp, io);
            LaConnector::copy_local(out, io, count(unfold ? large_ : small_), rect_);
            LaConnector::synchronize(rect_);
            return;
        }
#endif
        products(unfold, in, local_u_.data(), host_tmp_.data(), out);
    }

    void apply_real_cached(const double *in, double *out, bool unfold)
    {
        if (!u_cached_ || !u_is_real_)
            throw std::logic_error("apply_real_cached requires cached real U");
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (device_)
        {
            auto *du = reinterpret_cast<double *>(device_->data());
            auto *tmp = du + local_u_real_.size();
            auto *io = tmp + local_u_real_.size();
            LaConnector::copy_local(io, in, count(unfold ? small_ : large_), rect_);
            products_real(unfold, io, du, tmp, io);
            LaConnector::copy_local(out, io, count(unfold ? large_ : small_), rect_);
            LaConnector::synchronize(rect_);
            return;
        }
#endif
        products_real(unfold, in, local_u_real_.data(), host_tmp_real_.data(), out);
    }

    void apply(const ComplexMatrix &u, const Z *in, Z *out, bool unfold)
    {
        if (fixed_u_ && fixed_u_ != &u)
            throw std::invalid_argument("ABF projection bound to another transformation");
        if (!fixed_u_ || !u_cached_) set_U(u);
        apply_cached(in, out, unfold);
    }
};
}  // namespace librpa_int
