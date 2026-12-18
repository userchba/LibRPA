#pragma once

#include <algorithm>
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
// and mixes atoms. Only the input and output are stored as atom pairs outside.
class DistributedAbfProjection
{
    using Z = std::complex<double>;
    // Only bind an immutable U whose lifetime encloses the projection phase.
    const ComplexMatrix *fixed_u_;
    bool prepared_ = false;
    ArrayDesc large_, small_, rect_;
    std::vector<Z> local_u_, host_tmp_;
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
    std::optional<ddla::vector<Z>> device_;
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

public:
    DistributedAbfProjection(const BlacsCtxtHandler &grid, int n, int m, bool request_gpu,
                             const ComplexMatrix *fixed_u = nullptr)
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
                // Both products share the queue. The second can overwrite the
                // first product's input. Empty ranks still join both calls.
                const auto square = std::max({std::size_t(1), count(large_), count(small_)});
                try
                {
                    device_.emplace(h, 2 * rect_size + square);
                }
                catch (const std::exception &e)
                {
                    // Collectively select host buffers before starting any GEMM.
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

    void apply(const ComplexMatrix &u, const Z *in, Z *out, bool unfold)
    {
        if (u.nr != rect_.m() || u.nc != rect_.n())
            throw std::invalid_argument("ABF projection requires a small-by-large transformation");
        if (fixed_u_ && fixed_u_ != &u)
            throw std::invalid_argument("ABF projection bound to another transformation");
        if (!prepared_)
        {
            // Precompute the block-cyclic indices before transposing the local tile.
            std::vector<int> rows(rect_.m_loc()), cols(rect_.n_loc());
            for (int i = 0; i < rect_.m_loc(); ++i) rows[i] = rect_.indx_l2g_r(i);
            for (int j = 0; j < rect_.n_loc(); ++j) cols[j] = rect_.indx_l2g_c(j);
            constexpr int tile = 32;
#pragma omp parallel for schedule(static) if (count(rect_) >= 65536)
            for (int j0 = 0; j0 < rect_.n_loc(); j0 += tile)
                for (int i = 0; i < rect_.m_loc(); ++i)
                    for (int j = j0; j < std::min(j0 + tile, rect_.n_loc()); ++j)
                        local_u_[i + std::size_t(j) * rect_.lld()] = u(rows[i], cols[j]);
        }
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (device_)
        {
            auto du = device_->data();
            auto tmp = du + local_u_.size();
            auto io = tmp + local_u_.size();
            if (!prepared_) LaConnector::copy_local(du, local_u_.data(), count(rect_), rect_);
            LaConnector::copy_local(io, in, count(unfold ? small_ : large_), rect_);
            products(unfold, io, du, tmp, io);
            LaConnector::copy_local(out, io, count(unfold ? large_ : small_), rect_);
            LaConnector::synchronize(rect_);
            prepared_ = fixed_u_ != nullptr;
            return;
        }
#endif
        products(unfold, in, local_u_.data(), host_tmp_.data(), out);
        prepared_ = fixed_u_ != nullptr;
    }
};
}  // namespace librpa_int
