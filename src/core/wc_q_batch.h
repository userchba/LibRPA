#pragma once

#include <algorithm>
#include <complex>
#include <map>
#include <utility>
#include <vector>

#include "../math/matrix_m.h"
#include "../math/vector3_order.h"
#include "../mpi/base_blacs.h"
#include "atomic_basis.h"

namespace librpa_int
{
// Each BLACS element has exactly one source. Send only the upper atom
// pairs, including *both* triangles within diagonal pairs. The same index
// plan applies to every q and frequency after full-grid restoration.
class WcQCollector
{
    using Q = Vector3_Order<double>;
    using Z = std::complex<double>;
    struct Target
    {
        int pair, offset;
    };
    const AtomicBasis &basis;
    const ArrayDesc &desc;
    const MpiCommHandler &comm;
    std::vector<atpair_t> pairs;
    std::vector<std::vector<int>> from;
    std::vector<std::vector<Target>> to;
    int capacity = 0;

public:
    WcQCollector(const AtomicBasis &abf, const ArrayDesc &ad, const MpiCommHandler &world)
        : basis(abf), desc(ad), comm(world) {}

    bool prepare(std::size_t limit = 0)
    {
        capacity = 0;
        // Bound index maps as well as the MPI int counts. Unusual layouts
        // and large distributed matrices retain the existing LibRI route.
        const auto n = basis.nb_total;
        if (!n || n > 2048 || basis.n_atoms > 256 || int(n) != desc.m() || desc.n() != desc.m() ||
            desc.nprows() * desc.npcols() != comm.nprocs || desc.myid() != comm.myid)
            return false;
        int relation = MPI_UNEQUAL;
        MPI_Comm_compare(desc.comm(), comm.comm, &relation);
        if (relation != MPI_IDENT && relation != MPI_CONGRUENT) return false;

        pairs.clear();
        from.clear();
        to.clear();
        from.resize(comm.nprocs);
        to.resize(comm.nprocs);
        std::vector<int> ranks(comm.nprocs);
        for (int r = 0; r < desc.nprows(); ++r)
            for (int c = 0; c < desc.npcols(); ++c)
                ranks[r * desc.npcols() + c] = desc.get_pnum(r, c);

        // Both sides traverse a peer's pairs and their row-major entries
        // in the same order. No matrix indices are sent over the network.
        int entries = 0;
        for (int r = 0; r < desc.nprows(); ++r)
            for (int c = 0; c < desc.npcols(); ++c)
            {
                const int owner = ranks[r * desc.npcols() + c];
                for (const auto &[i, j] : dispatch_upper_triangular_tasks(
                         basis.n_atoms, owner, desc.nprows(), desc.npcols(), r, c))
                {
                    const int i0 = basis.get_global_index(i, 0), j0 = basis.get_global_index(j, 0);
                    const int ni = basis[i], nj = basis[j];
                    for (int a = 0; a < ni; ++a)
                    {
                        const int x = desc.indx_g2l_r(i0 + a);
                        if (x < 0 && owner != comm.myid) continue;
                        for (int b = 0; b < nj; ++b)
                        {
                            const int y = desc.indx_g2l_c(j0 + b);
                            if (x >= 0 && y >= 0)
                            {
                                from[owner].push_back(x + y * desc.m_loc());
                                ++entries;
                            }
                            if (owner == comm.myid)
                            {
                                const int source = ranks[desc.g2p_r()[i0 + a] * desc.npcols() +
                                                         desc.g2p_c()[j0 + b]];
                                to[source].push_back({int(pairs.size()), a * nj + b});
                                ++entries;
                            }
                        }
                    }
                    if (owner == comm.myid) pairs.emplace_back(i, j);
                }
            }
        constexpr std::size_t max_bytes = std::size_t(128) << 20;
        const auto budget = limit ? std::min(limit, max_bytes) : max_bytes;
        capacity = std::min<std::size_t>(64, budget / (sizeof(Z) * std::max(entries, 1)));
        comm.allreduce(MPI_IN_PLACE, &capacity, 1, MPI_MIN);
        return capacity >= 2;
    }

    // Return zero before consuming any input if any rank needs the fallback.
    int collect(std::map<Q, Matz> &tiles, atom_mapping<std::map<Q, Matz>>::pair_t_old &out) const
    {
        if (capacity < 2 || tiles.size() < 2) return 0;
        int valid = 1;
        for (const auto &[q, v] : tiles)
            if (!v.is_col_major() || v.nr() != desc.m_loc() || v.nc() != desc.n_loc()) valid = 0;
        comm.allreduce(MPI_IN_PLACE, &valid, 1, MPI_MIN);
        if (!valid) return 0;

        const int p = comm.nprocs;
        std::vector<int> send(p), recv(p), start(p + 1), offset(p + 1);
        std::vector<Z> packed, received;
        int windows = 0;
        while (!tiles.empty())
        {
            const int count = std::min<std::size_t>(capacity, tiles.size());
            for (int r = 0; r < p; ++r)
            {
                send[r] = count * from[r].size();
                recv[r] = count * to[r].size();
                start[r + 1] = start[r] + send[r];
                offset[r + 1] = offset[r] + recv[r];
            }
            packed.resize(start[p]);
            received.resize(offset[p]);
            std::vector<Q> qs;
            for (int k = 0; k < count; ++k)
            {
                auto tile = tiles.begin();
                qs.push_back(tile->first);
                const auto *data = tile->second.ptr();
                for (int r = 0; r < p; ++r)
                {
                    auto pos = start[r] + k * from[r].size();
                    for (int index : from[r]) packed[pos++] = data[index];
                }
                tiles.erase(tile);
            }
            MPI_Alltoallv(packed.data(), send.data(), start.data(), MPI_C_DOUBLE_COMPLEX,
                          received.data(), recv.data(), offset.data(), MPI_C_DOUBLE_COMPLEX, comm.comm);
            std::vector<Z *> blocks(pairs.size());
            for (int k = 0; k < count; ++k)
            {
                int index = 0;
                for (const auto &[i, j] : pairs)
                {
                    auto &v = out[i][j][qs[k]];
                    v = Matz(basis[i], basis[j], MAJOR::ROW);
                    blocks[index++] = v.ptr();
                }
                for (int r = 0; r < p; ++r)
                {
                    auto pos = offset[r] + k * to[r].size();
                    for (const auto &dst : to[r]) blocks[dst.pair][dst.offset] = received[pos++];
                }
            }
            ++windows;
        }
        return windows;
    }
};
}  // namespace librpa_int
