#pragma once

#if defined(LIBRPA_USE_LIBRI) && defined(LIBRPA_USE_DDLA)
#include "dielecmodel.h"
#include <ddla/ddla_vector.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <complex>
#include <optional>
#include <vector>

namespace librpa_int::gamma_wing
{
using Z = std::complex<double>;

// One k group, closed shell, exact Gamma. The Fourier coefficients are real,
// but neither the eigenvectors nor the velocity matrix need to be real.
// DDLA operations are rank-local. velocity[axis] is a complete (upper, lower)
// band matrix, or the local block of the layout pairs (lower, upper) if given.
inline bool contract(ddla::DdlaHandle_t h, const BlacsCtxtHandler &grid,
                     const ArrayDesc &wf, const ComplexMatrix *local_u,
                     const ArrayDesc &ao, const AtomicBasis &basis, const AtomicBasis &aux,
                     const HeadwingCsIJKMap &cs, const matrix &energy, const matrix &weight,
                     const std::vector<ComplexMatrix> &velocity, const std::vector<double> &omega,
                     std::vector<Z> &result, const ArrayDesc *pairs = nullptr)
{
    const int n = wf.m(), bands = wf.n(), nr = ao.m_loc(), nc = ao.n_loc();
    const int na = static_cast<int>(aux.nb_total);
    const auto comm = grid.comm();
    auto all = [&](int ok) {
        MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm);
        return ok != 0;
    };
    // Same 1e-8 cut as the general path: SCF smearing can leave degenerate
    // closed-shell states at 2 - O(1e-13) instead of exactly 2.
    constexpr double occ_tol = 1.e-8;
    int occ = 0;
    while (occ < bands && std::abs(weight(0, occ) - 2.) <= occ_tol) ++occ;
    bool eligible = h && occ > 0 && occ < bands && !omega.empty() && omega.size() <= INT_MAX/3 &&
                    wf.ictxt() == grid.ictxt && ao.ictxt() == grid.ictxt &&
                    n == ao.m() && n == ao.n() && nr && nc && velocity.size() == 3 &&
                    (!pairs || pairs->ictxt() == grid.ictxt) &&
                    basis.n_atoms == aux.n_atoms && basis.nb_total == std::size_t(n) &&
                    (wf.m_loc() == 0 || wf.n_loc() == 0 ||
                     (local_u && local_u->c && local_u->size == wf.m_loc()*wf.n_loc()));
    for (int j = occ; j < bands; ++j) eligible &= std::abs(weight(0,j)) <= occ_tol;
    // Bound the replicated wave functions and BLAS leading dimensions.
    constexpr std::size_t max_words = (256u << 20)/sizeof(Z);
    eligible &= std::size_t(n)*bands <= max_words && std::size_t(nr)*nc <= INT_MAX;
    if (!all(eligible)) return false;

    const int empty = bands - occ, channels = 3 * int(omega.size());
    const int pitch = nr * nc;
    const int row0 = ao.indx_l2g_r(0), col0 = ao.indx_l2g_c(0);
    const auto &first = basis.get_part_range();
    std::size_t largest = 0;
    for (int i = 0; i < nr; ++i) eligible &= ao.indx_l2g_r(i) == row0+i;
    for (int j = 0; j < nc; ++j) eligible &= ao.indx_l2g_c(j) == col0+j;
    for (std::size_t a = 0; a < basis.n_atoms; ++a)
        largest = std::max(largest, std::min<std::size_t>(nr,basis[a])*nc*aux[a]);
    // Do not replicate a full AO response for every auxiliary function.
    const std::size_t workspace = std::size_t(pitch)*channels + largest +
        std::size_t(n)*bands + std::size_t(occ)*(empty+std::max(nr,nc)) + std::size_t(na)*channels;
    if (!all(eligible && workspace <= (std::size_t(2)<<30)/sizeof(Z))) return false;

    std::vector<Z> u;
    try { u.resize(std::size_t(n)*bands); }
    catch (const std::bad_alloc &) { eligible = false; }
    if (!all(eligible)) return false;
    for (int j = 0; j < wf.n_loc(); ++j)
        for (int i = 0; i < wf.m_loc(); ++i)
        {
            const int b = wf.indx_l2g_c(j);
            const Z z = local_u->c[i + std::size_t(j)*wf.lld()];
            u[wf.indx_l2g_r(i) + std::size_t(b)*n] = b < occ ? std::conj(z) : z;
        }
    MPI_Allreduce(MPI_IN_PLACE, u.data(), int(u.size()), MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm);

    // Private outputs until all ranks succeed. DDLA work that fails on one rank
    // is skipped there, so all ranks still make the same MPI calls.
    const auto attempt = [&](const auto &work) {
        if (!eligible) return;
        try { work(); }
        catch (const std::exception &e)
        {
            global::ofs_myid << "Gamma wing DDLA fallback: " << e.what() << '\n';
            eligible = false;
        }
    };
    auto copy = [&](Z *dst, const Z *src, std::size_t len) {
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(h,dst,src,len*sizeof(Z)));
    };
    auto sync = [&] { ddla::DDLA_CHECK(ddla::ddlaSynchronize(h)); };
    std::optional<ddla::vector<Z>> storage;
    std::vector<Z> values, weights, blocks;
    attempt([&] {
        ddla::DDLA_CHECK(ddla::ddlaSetDevice(h));
        storage.emplace(h, workspace);
        weights.resize(std::size_t(occ)*empty);
        blocks.resize(largest);
        values.resize(std::size_t(na)*channels);
    });
    if (!all(eligible)) return false;
    Z *du = storage->data(), *f = du + u.size(), *tmp = f + weights.size();
    Z *d = tmp + std::size_t(occ)*std::max(nr,nc), *c = d + std::size_t(channels)*pitch;
    Z *out = c + largest;
    const auto *unocc = du + std::size_t(n)*occ;
    attempt([&] {
        copy(du,u.data(),u.size());
        copy(out,values.data(),values.size());
    });
    for (int l = 0; l < channels; ++l)
    {
        // D = conj(U_occ) F U_empty^T.  C is one-sided and real,
        // so each local tile needs D_ij + D_ji, not a Hermitian sum.
        const auto &v = velocity[l%3];
        const double w = omega[l/3];
        const auto set_weight = [&](int i, int j, const Z &value) {
            const double gap = energy(0,occ+j)-energy(0,i);
            weights[i+std::size_t(j)*occ] = value/(gap*gap+w*w);
        };
        if (pairs)
        {
            // Sum the weighted elements of one channel; no rank collects the velocity.
            std::fill(weights.begin(),weights.end(),Z{});
#pragma omp parallel for schedule(static)
            for (int row = 0; row < v.nr; ++row)
            {
                const int j = pairs->indx_l2g_c(row)-occ;
                for (int column = 0; j >= 0 && column < v.nc; ++column)
                {
                    const int i = pairs->indx_l2g_r(column);
                    if (i < occ) set_weight(i,j,v(row,column));
                }
            }
            MPI_Allreduce(MPI_IN_PLACE,weights.data(),int(weights.size()),
                          MPI_CXX_DOUBLE_COMPLEX,MPI_SUM,comm);
        }
        else
        {
#pragma omp parallel for schedule(static)
            for (int j = 0; j < empty; ++j)
                for (int i = 0; i < occ; ++i) set_weight(i,j,v(occ+j,i));
        }
        attempt([&] {
            copy(f,weights.data(),weights.size());
            auto *tile = d + std::size_t(l)*pitch; // column-major [nc, nr]
            ddla::gemm<Z>(h,'N','T',occ,nc,empty,1.,f,occ,unocc+col0,n,0.,tmp,occ);
            ddla::gemm<Z>(h,'T','T',nc,nr,occ,1.,tmp,occ,du+row0,n,0.,tile,nc);
            ddla::gemm<Z>(h,'N','T',occ,nr,empty,1.,f,occ,unocc+row0,n,0.,tmp,occ);
            ddla::gemm<Z>(h,'N','N',nc,nr,occ,1.,du+col0,n,tmp,occ,1.,tile,nc);
            sync(); // host weights are reused on the next channel
        });
    }
    attempt([&] {
        for (std::size_t a = 0; a < basis.n_atoms; ++a)
        {
            const int begin = std::max(row0,int(first[a]));
            const int rows = std::min(row0+nr,int(first[a]+basis[a]))-begin;
            const auto it = cs.find(a);
            if (rows <= 0 || it == cs.end()) continue;
            const int width = int(aux[a]), k = rows*nc;
            std::fill_n(blocks.data(),std::size_t(k)*width,Z{});
            for (const auto &[key,t] : it->second)
            {
                if (key.second != 0) continue;
                const auto b = key.first;
                const int left = std::max(col0,int(first.at(b)));
                const int cols = std::min(col0+nc,int(first[b]+basis[b]))-left;
                if (cols <= 0) continue;
                if (t.shape.size()!=3 || t.shape[0]!=aux[a] ||
                    t.shape[1]!=basis[a] || t.shape[2]!=basis[b])
                    throw std::runtime_error("Invalid Gamma wing coefficient tile");
                for (int mu = 0; mu < width; ++mu)
                    for (int i = 0; i < rows; ++i)
                    {
                        auto src = t.ptr() + (std::size_t(mu)*basis[a]+begin+i-first[a])*basis[b]
                                   + (left-first[b]);
                        std::copy_n(src,cols,blocks.data()+std::size_t(mu)*k+i*nc+(left-col0));
                    }
            }
            copy(c,blocks.data(),std::size_t(k)*width);
            ddla::gemm<Z>(h,'T','N',width,channels,k,1.,c,k,d+(begin-row0)*nc,pitch,
                          0.,out+aux.get_part_range()[a],na);
            sync();
        }
        copy(values.data(),out,values.size());
        sync();
    });
    if (!all(eligible)) return false;
    for (int mu = 0; mu < na; ++mu)
        for (int l = 0; l < channels; ++l)
            result[std::size_t(mu)*channels+l] = std::conj(values[mu+std::size_t(l)*na]);
    return true;
}
} // namespace librpa_int::gamma_wing
#endif
