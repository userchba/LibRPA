#pragma once
#include "gamma_optics.h"
#include "../mpi/collective_stage.h"
#include <algorithm>
#include <climits>

namespace librpa_int::gamma_wing
{
using Z = GammaOptics::Z;

struct Panels
{
    int n, occ, nr, nc, channels, bo, be;
    Panels(int n_, int occ_, int nr_, int nc_, int channels_, int empty)
        : n(n_), occ(occ_), nr(nr_), nc(nc_), channels(channels_),
          bo(std::min(128,occ)), be(std::min(384,empty)) {}
    std::size_t scratch() const
    {
        return std::size_t(n)*(bo+be) + bo*be + std::size_t(bo)*(nr+nc)*channels;
    }
    // Each band entry has exactly one writer. Reduce only active rectangular
    // panels, then keep the two partial F U_empty^T products local to the AO
    // tile. Their sum uses a plain transpose, not an adjoint.
    template<class Energy, class Copy, class Gemm, class Sync>
    void form(const MpiCommHandler &comm, const GammaOptics &opt, const Z *u,
              const Energy &energy, const std::vector<double> &omega, int row0, int col0,
              Z *work, Z *d, Copy copy, Gemm gemm, Sync sync) const
    {
        const auto &wf = opt.layout;
        std::vector<Z> panel,weights;
        const int bands = wf.n(), pitch = nr*nc;
        collective_all_stage(comm,"Allocate Gamma panels",[&] {
            if (bo <= 0 || be <= 0 || n != wf.m() || !u || channels != 3*int(omega.size()) ||
                std::size_t(n+3*bo)*be > INT_MAX || std::size_t(n)*bo > INT_MAX)
                throw std::runtime_error("Invalid Gamma panel dimensions");
            panel.resize(std::max(n*bo,(n+3*bo)*be));
            weights.resize(bo*be);
        });
        Z *uo = work, *ue = uo + n*bo, *f = ue + n*be, *tmp = f + bo*be;
        auto gather = [&](int first, int count, int start, int no) {
            const int words = count*(n+3*no);
            std::fill_n(panel.data(),words,Z{});
            for (int j = 0; j < count; ++j)
            {
                const int jl = wf.indx_g2l_c(first+j);
                if (jl < 0) continue;
                const std::size_t off = std::size_t(jl)*wf.lld();
                for (int i = 0; i < wf.m_loc(); ++i)
                {
                    const auto z = u[off+i];
                    panel[j*n+wf.indx_l2g_r(i)] = no ? z : std::conj(z);
                }
                for (int i = 0; i < no; ++i)
                {
                    const int il = wf.indx_g2l_r(start+i);
                    if (il < 0) continue;
                    for (int a = 0; a < 3; ++a)
                        panel[count*n+(a*count+j)*no+i] = std::conj(opt.upper[a][off+il]);
                }
            }
            if (comm.nprocs > 1)
                MPI_Allreduce(MPI_IN_PLACE,panel.data(),words,MPI_CXX_DOUBLE_COMPLEX,MPI_SUM,comm.comm);
        };
        for (int io = 0; io < occ; io += bo)
        {
            const int no = std::min(bo,occ-io);
            gather(io,no,0,0);
            collective_all_stage(comm,"Stage Gamma occupied panel",[&] {
                copy(uo,panel.data(),n*no);
                sync();
            });
            for (int ie = occ; ie < bands; ie += be)
            {
                const int ne = std::min(be,bands-ie);
                gather(ie,ne,io,no);
                collective_all_stage(comm,"Contract Gamma empty panel",[&] {
                    copy(ue,panel.data(),n*ne);
                    for (int l = 0; l < channels; ++l)
                    {
                        const double w = omega[l/3];
                        const Z *v = panel.data()+ne*n+(l%3)*ne*no;
#pragma omp parallel for schedule(static) if(ne*no >= 32768)
                        for (int j = 0; j < ne; ++j)
                            for (int i = 0; i < no; ++i)
                            {
                                double gap = energy(0,ie+j)-energy(0,io+i);
                                weights[j*no+i] = v[j*no+i]/(gap*gap+w*w);
                            }
                        copy(f,weights.data(),no*ne);
                        Z *t = tmp + std::size_t(l)*no*(nc+nr);
                        double beta = ie == occ ? 0. : 1.;
                        gemm('N','T',no,nc,ne,f,no,ue+col0,n,beta,t,no);
                        gemm('N','T',no,nr,ne,f,no,ue+row0,n,beta,t+no*nc,no);
                        sync();
                    }
                });
            }
            collective_all_stage(comm,"Contract Gamma occupied panel",[&] {
                for (int l = 0; l < channels; ++l)
                {
                    Z *tile = d + std::size_t(l)*pitch;
                    Z *t = tmp + std::size_t(l)*no*(nc+nr);
                    gemm('T','T',nc,nr,no,t,no,uo+row0,n,io ? 1. : 0.,tile,nc);
                    gemm('N','N',nc,nr,no,uo+col0,n,t+no*nc,no,1.,tile,nc);
                }
                sync();
            });
        }
    }
};
}
