#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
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
    using Z = std::complex<double>;
    ArrayDesc large_, small_, rect_;
    std::size_t rect_size_ = 1;
    // The tile of the last set_U and its key in the transformation.
    Matz local_u_;
    const Matz *u_key_ = nullptr;
    std::vector<Z> host_tmp_;
    std::vector<double> local_u_real_, host_tmp_real_;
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
    DistributedAbfProjection(const BlacsCtxtHandler &grid, int n, int m, bool request_gpu)
        : large_(grid), small_(grid), rect_(AbfTransform(grid, m, n).desc)
    {
        // All three DDLA descriptors must agree along each contracted axis.
        const int block = rect_.mb();
        small_.init(m, m, block, block, 0, 0);
        large_.init(n, n, block, block, 0, 0);
        rect_size_ = std::max<std::size_t>(1, count(rect_));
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
                    device_.emplace(h, 2 * rect_size_ + square);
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
        host_tmp_.resize(rect_size_);
    }

    const ArrayDesc &large() const { return large_; }
    const ArrayDesc &small() const { return small_; }
    bool on_device() const { return host_tmp_.empty(); }
    bool u_is_real() const { return u_is_real_; }

    // Collective on the grid of u, which can be larger than the grid of this object.
    void set_U(const AbfTransform &u, const Vector3_Order<double> &q)
    {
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
                LaConnector::copy_local(device_->data(), std::as_const(local_u_).ptr(), count(rect_), rect_);
                LaConnector::synchronize(rect_);
            }
        }
#endif
    }

    void apply_cached(const Z *in, Z *out, bool unfold)
    {
        if (u_key_ == nullptr) throw std::logic_error("set_U must be called before apply_cached");
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (device_)
        {
            // If set_U uploaded real U, ensure complex du is uploaded
            if (u_is_real_)
            {
                LaConnector::copy_local(device_->data(), std::as_const(local_u_).ptr(), count(rect_), rect_);
                u_is_real_ = false;
            }
            auto du = device_->data();
            auto tmp = du + rect_size_;
            auto io = tmp + rect_size_;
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
        if (u_key_ == nullptr || !u_is_real_)
            throw std::logic_error("apply_real_cached requires cached real U");
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (device_)
        {
            auto *du = reinterpret_cast<double *>(device_->data());
            auto *tmp = du + rect_size_;
            auto *io = tmp + rect_size_;
            LaConnector::copy_local(io, in, count(unfold ? small_ : large_), rect_);
            products_real(unfold, io, du, tmp, io);
            LaConnector::copy_local(out, io, count(unfold ? large_ : small_), rect_);
            LaConnector::synchronize(rect_);
            return;
        }
#endif
        products_real(unfold, in, local_u_real_.data(), host_tmp_real_.data(), out);
    }

    void apply(const AbfTransform &u, const Vector3_Order<double> &q, const Z *in, Z *out,
               bool unfold)
    {
        if (u_key_ != &u.tiles.at(q)) set_U(u, q);
        apply_cached(in, out, unfold);
    }
};
}  // namespace librpa_int
