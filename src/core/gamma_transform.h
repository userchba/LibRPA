#pragma once

#include <map>
#include <vector>
#include "../math/complexmatrix.h"
#include "../math/vector3_order.h"
#include "../mpi/base_blacs.h"

namespace librpa_int
{
// Only the standalone one-shot driver may bind this alternative to its
// (empty) dataset map. The scope encloses one synchronous sigma build.
// The library owns the TLS slot, including for dynamically linked drivers.
struct GammaTransform
{
    using Map = std::map<Vector3_Order<double>, ComplexMatrix>;
    const Map *key;
    ArrayDesc rect;
    std::vector<double> values;

    GammaTransform(const Map &dataset_map, const BlacsCtxtHandler &grid, int m, int n)
        : key(&dataset_map), rect(grid)
    {
        ArrayDesc small(grid);
        small.init_square_blk_capped(m, m, 2048, 0, 0);
        rect.init(m, n, small.mb(), small.mb(), 0, 0);
    }

    static const GammaTransform *active(const Map *key = nullptr);
    class Scope
    {
    public:
        explicit Scope(const GammaTransform &u);
        Scope(const Scope &) = delete;
        Scope &operator=(const Scope &) = delete;
        ~Scope();
    };
};
} // namespace librpa_int
