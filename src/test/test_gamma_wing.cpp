#include "../core/gamma_wing.h"
#include <iostream>

using namespace librpa_int;
using gamma_wing::Z;

static void check(const BlacsCtxtHandler &grid, ddla::DdlaHandle_t handle)
{
    const AtomicBasis basis(std::vector<std::size_t>{2,5,4});
    const AtomicBasis aux(std::vector<std::size_t>{4,3,6});
    constexpr int n = 11, bands = 9, occ = 3;
    const std::vector<double> omega{0.,0.41,1.26};
    ArrayDesc wf(grid), ao(grid);
    wf.init(n,bands,3,2,0,0);
    ao.init_1b1p(n,n,0,0);
    auto u = [](int i,int j){ return Z(0.17*i-0.09*j,0.03*i*j-0.31); };
    ComplexMatrix local(wf.n_loc(),wf.m_loc());
    for (int j = 0; j < wf.n_loc(); ++j)
        for (int i = 0; i < wf.m_loc(); ++i)
            local(j,i) = u(wf.indx_l2g_r(i),wf.indx_l2g_c(j));
    matrix energy(1,bands), weight(1,bands);
    std::vector<ComplexMatrix> v(3, ComplexMatrix(bands,bands));
    for (int j = 0; j < bands; ++j)
    {
        energy(0,j) = 0.47*j;
        weight(0,j) = j < occ ? 2. : 0.;
        for (int i = 0; i < bands; ++i)
            for (int a = 0; a < 3; ++a) v[a](j,i) = Z(0.02*(i+j+a),0.04*(i-j));
    }
    HeadwingCsIJKMap cs;
    std::vector<Z> ref(aux.nb_total*omega.size()*3), got(ref.size());
    for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t b = 0; b < 3; ++b)
        {
            if (a == 1 && b == 0) continue;
            RI::Tensor<Z> t({aux[a],basis[a],basis[b]});
            for (std::size_t mu = 0; mu < aux[a]; ++mu)
                for (std::size_t i = 0; i < basis[a]; ++i)
                    for (std::size_t j = 0; j < basis[b]; ++j)
                    {
                        const int r = basis.get_part_range()[a]+i, c = basis.get_part_range()[b]+j;
                        const double x = std::sin(0.21*r+0.13*c+mu);
                        t(mu,i,j) = x;
                        for (int m = 0; m < occ; ++m)
                            for (int l = occ; l < bands; ++l)
                            {
                                const Z y = x*(std::conj(u(r,m))*u(c,l)+std::conj(u(c,m))*u(r,l));
                                const double gap = energy(0,l)-energy(0,m);
                                for (std::size_t f = 0; f < omega.size(); ++f)
                                    for (int d = 0; d < 3; ++d)
                                        ref[((aux.get_part_range()[a]+mu)*omega.size()+f)*3+d]
                                            += std::conj(y*v[d](l,m))/(gap*gap+omega[f]*omega[f]);
                            }
                    }
            cs[a][{b,0}] = std::move(t);
        }
    auto run = [&] { return gamma_wing::contract(handle,grid,wf,&local,ao,basis,aux,cs,
                                                 energy,weight,v,omega,got); };
    if (!run()) throw std::runtime_error("Gamma wing did not dispatch");
    MPI_Allreduce(MPI_IN_PLACE, got.data(), int(got.size()), MPI_CXX_DOUBLE_COMPLEX,MPI_SUM,grid.comm());
    double err = 0, norm = 0;
    for (std::size_t i = 0; i < got.size(); ++i)
    {
        err += std::norm(got[i]-ref[i]);
        norm += std::norm(ref[i]);
    }
    if (!grid.myid) std::cout << "Gamma wing relative error " << std::sqrt(err/norm) << std::endl;
    if (!(std::sqrt(err/norm) < 1.e-12)) throw std::runtime_error("Gamma wing mismatch");
    {
        GammaOptics opt(wf);
        for (auto &m : opt.upper) m.resize(opt.size());
        for (int j = 0; j < wf.n_loc(); ++j)
            for (int i = 0; i < wf.m_loc(); ++i)
                if (wf.indx_l2g_r(i) < occ && wf.indx_l2g_c(j) >= occ)
                    for (int a = 0; a < 3; ++a)
                        opt.upper[a][std::size_t(j)*wf.lld()+i] = v[a](wf.indx_l2g_r(i),wf.indx_l2g_c(j));
        GammaOptics::Scope bind(opt);
        if (!gamma_wing::contract(handle,grid,wf,&local,ao,basis,aux,cs,energy,weight,{},omega,got))
            throw std::runtime_error("Distributed Gamma wing did not dispatch");
        MPI_Allreduce(MPI_IN_PLACE,got.data(),int(got.size()),MPI_CXX_DOUBLE_COMPLEX,MPI_SUM,grid.comm());
        double residual = 0;
        for (std::size_t i = 0; i < got.size(); ++i) residual += std::norm(got[i]-ref[i]);
        if (!grid.myid) std::cout << "Distributed wing relative error " << std::sqrt(residual/norm) << std::endl;
        if (!(std::sqrt(residual/norm) < 1.e-12)) throw std::runtime_error("Distributed Gamma wing mismatch");
    }
    const auto saved = got;
    // Smearing round-off on closed-shell states must still dispatch.
    weight(0,occ-1) = 2.-1.9e-13;
    weight(0,occ) = 1.e-14;
    if (!run()) throw std::runtime_error("Near-integer occupancy did not dispatch");
    MPI_Allreduce(MPI_IN_PLACE, got.data(), int(got.size()), MPI_CXX_DOUBLE_COMPLEX,MPI_SUM,grid.comm());
    double near = 0;
    for (std::size_t i = 0; i < got.size(); ++i) near += std::norm(got[i]-ref[i]);
    if (!(std::sqrt(near/norm) < 1.e-12))
        throw std::runtime_error("Near-integer occupancy changed the wing");
    got = saved;
    weight(0,occ-1) = 2.;
    weight(0,occ) = 0.01;
    if (run() || got != saved) throw std::runtime_error("Fractional occupancy fallback");
    weight(0,occ) = 0.;
    if (gamma_wing::contract(grid.myid ? handle : nullptr,grid,wf,&local,ao,basis,aux,cs,
                             energy,weight,v,omega,got) || got != saved)
        throw std::runtime_error("Collective Gamma fallback");
}

int main(int argc, char **argv)
{
    int level;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&level);
    try
    {
        const bool gpu = argc == 2 && std::string(argv[1]) == "--gpu";
        BlacsCtxtHandler grid(MPI_COMM_WORLD);
        grid.init();
        grid.set_square_grid();
        grid.init_ddla_handle(gpu ? ddla::DdlaBackend::GPU : ddla::DdlaBackend::CPU);
        check(grid, gpu ? grid.ddla_handle : grid.ddla_cpu_handle);
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD,2);
    }
    MPI_Finalize();
}
