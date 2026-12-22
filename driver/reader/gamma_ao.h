#pragma once

#include "../../src/core/gamma_optics.h"
#include "../../src/mpi/collective_stage.h"
#include "../../src/math/matrix3.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace librpa::reader::gamma_ao
{
using namespace librpa_int;
using Z = GammaOptics::Z;
using Cell = std::array<int, 3>;

inline void require(bool ok)
{
    if (!ok) throw std::runtime_error("Invalid real Gamma AO CSR input or incompatible layout");
}

// Never construct a whole CSR line (legacy r(R) has one line per array).
// Keep sparse token offsets so the numeric conversion can run in parallel.
class Cursor
{
    std::ifstream f;
    std::array<char, 65536> buf;
    int pos = 0, end = 0;
    long long start = 0;
    int peek()
    {
        if (pos == end)
        {
            start += end;
            f.read(buf.data(), buf.size());
            end = int(f.gcount());
            pos = 0;
            if (!end)
            {
                require(f.eof());
                return -1;
            }
        }
        return static_cast<unsigned char>(buf[pos]);
    }
    void skip()
    {
        while (peek() >= 0 && peek() <= ' ') ++pos;
    }
    void token(char *out)
    {
        skip();
        int n = 0;
        while (peek() > ' ')
        {
            require(n < 95);
            if (out) out[n] = buf[pos];
            ++n;
            ++pos;
        }
        require(n != 0);
        if (out) out[n] = 0;
    }
public:
    explicit Cursor(const std::string &path) : f(path, std::ios::binary) { require(bool(f)); }
    void seek(long long at)
    {
        f.clear();
        f.seekg(at);
        require(bool(f));
        pos = end = 0;
        start = at;
    }
    std::string line()
    {
        skip();
        require(peek() >= 0);
        std::string s;
        while (peek() >= 0 && peek() != '\n')
        {
            require(s.size() < 8192);
            s += buf[pos++];
        }
        s.erase(s.find_last_not_of(" \t\r")+1);
        return s;
    }
    void comments()
    {
        skip();
        while (peek() == '#') { line(); skip(); }
    }
    bool done() { comments(); return peek() < 0; }
    int integer()
    {
        char a[96], *tail;
        token(a);
        errno = 0;
        long x = std::strtol(a, &tail, 10);
        require(!errno && !*tail && x >= INT_MIN && x <= INT_MAX);
        return int(x);
    }
    double number()
    {
        char a[96], *tail;
        token(a);
        double x = std::strtod(a, &tail);
        require(!*tail && std::isfinite(x));
        return x;
    }
    void index(int nnz, int step, std::vector<long long> &offset)
    {
        for (int k = 0; k < nnz; ++k)
        {
            if (k % step == 0) offset.push_back(start+pos);
            token(nullptr);
        }
    }
    void locate(const std::vector<long long> &offset, int step, int k)
    {
        seek(offset.at(k/step));
        for (int i = 0; i < k%step; ++i) token(nullptr);
    }
};

struct Block
{
    int nnz = 0;
    std::vector<long long> values, columns;
    std::vector<int> row;
};
using Index = std::map<std::pair<Cell,int>, Block>;

inline Index scan(const std::string &path, int n, int op, int step)
{
    Cursor f(path);
    int dim = -1, nr = -1;
    auto s = f.line();
    const bool modern = s.find("--- Ionic Step") != std::string::npos;
    if (modern)
    {
        while ((s = f.line()).find("CSR Format") == std::string::npos)
        {
            if (s.find("number of localized basis") != std::string::npos)
                dim = std::stoi(s);
            if (s.find("number of Bravais lattice vector R") != std::string::npos)
                nr = std::stoi(s);
        }
    }
    else
    {
        if (s.find("STEP:") == 0) s = f.line();
        require(s.find("Matrix Dimension") == 0);
        dim = std::stoi(s.substr(s.find_last_of(':')+1));
        s = f.line();
        require(s.find("Matrix number") == 0);
        nr = std::stoi(s.substr(s.find_last_of(':')+1));
    }
    require(dim == n && nr > 0);
    Index result;
    for (int ir = 0; ir < nr; ++ir)
    {
        f.comments();
        Cell cell{f.integer(), f.integer(), f.integer()};
        for (int a = 0; a < (op == 4 ? 3 : 1); ++a)
        {
            auto [it, added] = result.try_emplace(std::make_pair(cell, op+3*a));
            require(added);
            auto &b = it->second;
            b.nnz = f.integer();
            require(b.nnz >= 0 && b.nnz <= 1LL*n*n);
            b.row.resize(n+1);
            if (!modern && !b.nnz) continue;
            if (modern) require(f.line() == "# CSR values");
            f.index(b.nnz,step,b.values);
            if (modern) require(f.line() == "# CSR column indices");
            f.index(b.nnz,step,b.columns);
            if (modern) require(f.line() == "# CSR row pointers");
            for (int &r : b.row) r = f.integer();
            require(b.row.front() == 0 && b.row.back() == b.nnz &&
                    std::is_sorted(b.row.begin(),b.row.end()));
        }
    }
    require(f.done());
    return result;
}

struct Entry { int row, col; double value; };

// Parse disjoint ranges of complete rows and route sparse entries to their
// BLACS owners. Each translation is accumulated in lexicographic order.
inline void accumulate(const std::string &path, int kind, double scale, const Matrix3 &lat,
                       GammaOptics &data, const MpiCommHandler &comm)
{
    const auto &d = data.layout;
    const int n = d.m(), np = comm.nprocs, step = std::max(4096,n);
    Index index;
    int count = 0;
    std::vector<int> owners;
    std::unique_ptr<Cursor> v,c;
    collective_all_stage(comm, "Index distributed Gamma operators " + path, [&] {
        if (comm.is_root())
        {
            index = scan(path,n,kind,step);
            count = int(index.size());
        }
        v = std::make_unique<Cursor>(path);
        c = std::make_unique<Cursor>(path);
        require(d.nprocs() == np && d.myid() == comm.myid && d.m() == d.n());
        for (int i = 0; i < d.nprows(); ++i)
            for (int j = 0; j < d.npcols(); ++j) owners.push_back(d.get_pnum(i,j));
    });
    MPI_Bcast(&count,1,MPI_INT,0,comm.comm);
    auto it = index.begin();
    for (int k = 0; k < count; ++k)
    {
        int info[5]{};
        Block b;
        if (comm.is_root())
        {
            std::copy_n(it->first.first.data(),3,info);
            info[3] = it->first.second;
            b = std::move(it++->second);
            info[4] = b.nnz;
        }
        MPI_Bcast(info,5,MPI_INT,0,comm.comm);
        const int op = info[3], nnz = info[4];
        if (!nnz) continue;
        const int len = 1+(nnz-1)/step;
        collective_all_stage(comm,"Allocate Gamma CSR index",[&] {
            b.row.resize(n+1);
            b.values.resize(len);
            b.columns.resize(len);
        });
        MPI_Bcast(b.row.data(),n+1,MPI_INT,0,comm.comm);
        MPI_Bcast(b.values.data(),len,MPI_LONG_LONG,0,comm.comm);
        MPI_Bcast(b.columns.data(),len,MPI_LONG_LONG,0,comm.comm);
        const double dr[] = {info[0]*lat.e11+info[1]*lat.e21+info[2]*lat.e31,
                             info[0]*lat.e12+info[1]*lat.e22+info[2]*lat.e32,
                             info[0]*lat.e13+info[1]*lat.e23+info[2]*lat.e33};
        constexpr long long batch = 262144;
        for (long long base = 0; base < nnz; base += batch*np)
        {
            std::vector<Entry> send,recv;
            std::vector<int> sc(np),rc(np),sd(np),rd(np);
            collective_all_stage(comm,"Parse Gamma CSR rows",[&] {
                const auto cut = [&](int p) {
                    const auto target = std::min<long long>(nnz, base +
                        (std::min<long long>(nnz-base,batch*np)*p)/np);
                    return int(std::lower_bound(b.row.begin(),b.row.end(),target)-b.row.begin());
                };
                const int lo = cut(comm.myid), hi = cut(comm.myid+1);
                if (b.row[lo] == b.row[hi]) return;
                v->locate(b.values,step,b.row[lo]);
                c->locate(b.columns,step,b.row[lo]);
                std::vector<std::vector<Entry>> bins(np);
                for (int i = lo; i < hi; ++i)
                {
                    int prev = -1;
                    for (int p = b.row[i]; p < b.row[i+1]; ++p)
                    {
                        const int j = c->integer();
                        const double x = v->number()*scale;
                        require(j > prev && j < n && std::isfinite(x));
                        prev = j;
                        if (op && j < i) continue;
                        int owner = owners[d.g2p_r()[i]*d.npcols()+d.g2p_c()[j]];
                        bins.at(owner).push_back({i,j,x});
                    }
                }
                for (int p = 0; p < np; ++p)
                {
                    sd[p] = int(send.size()*sizeof(Entry));
                    sc[p] = int(bins[p].size()*sizeof(Entry));
                    send.insert(send.end(),bins[p].begin(),bins[p].end());
                }
            });
            MPI_Alltoall(sc.data(),1,MPI_INT,rc.data(),1,MPI_INT,comm.comm);
            collective_all_stage(comm,"Allocate Gamma CSR receive buffer",[&] {
                long long bytes = 0;
                for (int p = 0; p < np; ++p)
                {
                    rd[p] = int(bytes);
                    bytes += rc[p];
                    require(bytes <= INT_MAX);
                }
                recv.resize(bytes/sizeof(Entry));
            });
            MPI_Alltoallv(send.data(),sc.data(),sd.data(),MPI_BYTE,
                          recv.data(),rc.data(),rd.data(),MPI_BYTE,comm.comm);
            collective_all_stage(comm,"Accumulate Gamma CSR entries",[&] {
                for (const auto &e : recv)
                {
                    int i = d.indx_g2l_r(e.row), j = d.indx_g2l_c(e.col);
                    require(i >= 0 && j >= 0);
                    auto at = std::size_t(j)*d.lld()+i;
                    data.model[op][at] += e.value;
                    if (op < 2)
                        for (int a = 0; a < 3; ++a)
                            data.model[op+2+3*a][at] += Z(0,dr[a]*e.value);
                }
            });
        }
    }
}

inline void read(const std::array<std::string,3> &files, double energy, double length,
                 const Matrix3 &lat, GammaOptics &data, const MpiCommHandler &comm)
{
    const auto &d = data.layout;
    std::vector<Z> work;
    collective_all_stage(comm,"Allocate distributed Gamma operators",[&] {
        require(data.size() > 0 && d.m_loc() > 0 && d.n_loc() > 0 &&
                d.m() <= 46340 && d.m() == d.n());
        work.resize(data.size());
        for (auto &a : data.model) a.resize(data.size());
    });
    accumulate(files[0],0,energy,lat,data,comm);
    accumulate(files[1],1,1.,lat,data,comm);
    accumulate(files[2],4,length,lat,data,comm);
    // Mirror S and dS from their upper triangles. For position use
    // conj(r_ij + i*dS_ij) including the diagonal, as in the dense reader.
    for (int op : {0,1,3,6,9,4,7,10})
    {
        auto &a = data.model[op];
        const bool position = op >= 4 && (op-4)%3 == 0;
        ScalapackConnector::ptranc_f(d.m(),d.n(),1.,a.data(),1,1,d.desc,
                                    0.,work.data(),1,1,d.desc);
        for (int j = 0; j < d.n_loc(); ++j)
            for (int i = 0; i < d.m_loc(); ++i)
            {
                auto at = std::size_t(j)*d.lld()+i;
                int r = d.indx_l2g_r(i), c = d.indx_l2g_c(j);
                if (!op) data.hermiticity = std::max(data.hermiticity,std::abs(a[at]-work[at]));
                else if (position && r >= c) a[at] = work[at]-Z(0,1)*data.model[op-1][at];
                else if (r > c) a[at] = work[at];
                else if (r == c) a[at] = a[at].real();
            }
    }
}
}
