#ifdef LIBRPA_USE_LIBRI
#include "../core/ri.h"
#include "../core/direct_2d_bridge.h"
#endif
#include "../../driver/reader/gamma_ao.h"
#include "../core/gamma_panels.h"
#include "../math/lapack_connector.h"
#include <cassert>
#include <iostream>
#include <unistd.h>

using namespace librpa_int;
using Z = std::complex<double>;

static void check_ao(const BlacsCtxtHandler &g)
{
    constexpr int n = 11;
    ArrayDesc d(g);
    d.init(n,n,2,2,0,0);
    char path[] = "/tmp/ao-test-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) throw std::runtime_error("test file");
    close(fd);
    std::array<std::string,3> files{path,std::string(path)+"S",std::string(path)+"r"};
    for (int f = 0; f < 3; ++f)
    {
        std::ofstream out(files[f]);
        if (f==2) out<<"STEP: 0\nMatrix Dimension of r(R): 11\nMatrix number of r(R): 2\n";
        else out<<" --- Ionic Step 1 ---\n11 # number of localized basis\n2 # number of Bravais lattice vector R\n# CSR Format\n";
        for (int r : {1,-1})
        {
            out<<r<<" 0 0\n";
            for (int a = 0; a < (f==2 ? 3 : 1); ++a)
            {
                out<<n*n<<'\n';
                if (f!=2) out<<"# CSR values\n";
                for (int i=0;i<n;++i)
                    for (int j=0;j<n;++j)
                        out<<' '<<(i+2*j+5+a+r);
                if (f!=2) out<<"\n# CSR column indices";
                out<<'\n';
                for(int j=0;j<n*n;++j) out<<' '<<j%n;
                if (f!=2) out<<"\n# CSR row pointers";
                out<<'\n';
                for(int j=0;j<=n;++j) out<<' '<<j*n;
                out<<'\n';
            }
        }
    }
    GammaOptics data(d);
    librpa::reader::gamma_ao::read(files,0.5,2.,Matrix3{},data,g.comm_h());
    for (const auto &file:files) std::remove(file.c_str());
    for(int i=0;i<d.m_loc();++i)
        for(int j=0;j<d.n_loc();++j)
        {
            int r=d.indx_l2g_r(i), c=d.indx_l2g_c(j), t=i+j*d.lld();
            int u=std::min(r,c)+2*std::max(r,c)+5;
            assert(data.model[0][t]==Z(r+2*c+5));
            assert(data.model[1][t]==Z(2*u));
            assert(data.model[2][t]==Z(0,1));
            assert(data.model[3][t]==Z(0,r<c?2:r>c?-2:0));
            assert(data.model[4][t]==Z(4*u-(r>c?2:0)));
            assert(data.model[7][t]==Z(4*(u+1)));
            assert(data.model[10][t]==Z(4*(u+2)));
        }
}

static void check_wing(const BlacsCtxtHandler &g)
{
    constexpr int n=23,occ=8,nr=7,nc=4,r0=1,c0=14;
    ArrayDesc d(g);
    d.init(n,n,3,3,0,0);
    GammaOptics opt(d);
    auto wave=[](int i,int j){return Z(.05*i-.08*j,.14*i+.03*j);};
    auto vel=[](int a,int i,int j){return Z(.1*a+.3*i,.5-.12*j);};
    auto energy=[](int,int i){return .2*i;};
    std::vector<Z> u(opt.size());
    for(auto &a:opt.upper) a.resize(opt.size());
    for(int j=0;j<d.n_loc();++j)
        for(int i=0;i<d.m_loc();++i)
        {
            int r=d.indx_l2g_r(i), c=d.indx_l2g_c(j), t=i+j*d.lld();
            u[t]=wave(r,c);
            for(int a=0;a<3;++a) if(r<c) opt.upper[a][t]=vel(a,r,c);
        }
    std::vector<double> freq{.13,1.51};
    gamma_wing::Panels p(n,occ,nr,nc,6,n-occ);
    p.bo=3; p.be=7;
    std::vector<Z> tmp(p.scratch()),out(nr*nc*6);
    p.form(g.comm_h(),opt,u.data(),energy,freq,r0,c0,tmp.data(),out.data(),
        [](Z *dst,const Z *src,int k){std::copy_n(src,k,dst);},
        [](char a,char b,int m,int n,int k,const Z *x,int ldx,const Z *y,int ldy,
           double beta,Z *z,int ldz){
            LapackConnector::gemm_f(a,b,m,n,k,Z(1),x,ldx,y,ldy,Z(beta),z,ldz);
        }, []{});
    double err = 0.;
    for(int l=0;l<6;++l)
        for(int i=0;i<nr;++i)
            for(int j=0;j<nc;++j)
            {
                Z ref{};
                for(int a=0;a<occ;++a)
                    for(int b=occ;b<n;++b)
                    {
                        double gap=energy(0,b)-energy(0,a),w=freq[l/3];
                        ref+=(std::conj(wave(r0+i,a))*wave(c0+j,b)+
                              std::conj(wave(c0+j,a))*wave(r0+i,b))*
                              std::conj(vel(l%3,a,b))/(gap*gap+w*w);
                    }
                err=std::max(err,std::abs(out[l*nr*nc+i*nc+j]-ref));
            }
    assert(err<1.e-10);
    if(!g.myid) std::cout<<"Gamma optics checks passed, panel error "<<err<<std::endl;
}
#ifdef LIBRPA_USE_LIBRI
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
    std::vector<double> src(ld * desc.n_loc()), dst(src.size());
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
            for (int j = 0; j < desc.n_loc(); ++j)
                for (int i = 0; i < desc.m_loc(); ++i)
                    src[j * ld + i] = value(desc.indx_l2g_r(i), desc.indx_l2g_c(j));
            const auto blocks = extract.extract_real_gamma(src.data(), ld, grid.comm());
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
            scatter.scatter_gamma_upper_to_blacs<double, double>(blocks, 2.0, dst.data(), ld, grid.comm());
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
#endif

int main(int argc,char **argv)
{
    MPI_Init(&argc,&argv);
    {
        BlacsCtxtHandler grid(MPI_COMM_WORLD);
        grid.init();
        grid.set_square_grid();
        check_ao(grid);
        check_wing(grid);
#ifdef LIBRPA_USE_LIBRI
        check_direct_bridge(grid);
#endif
    }
    MPI_Finalize();
}
