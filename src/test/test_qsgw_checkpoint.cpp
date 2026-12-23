#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cassert>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "../core/qsgw/checkpoint.h"
#include "distributed_states.h"

using namespace librpa_int;
using namespace librpa_int::qsgw;
using librpa_test::DistributedStates;

namespace
{

constexpr int NK = 2, N = 5;

cplxdb number(const int i, const int j, const int k)
{
    return {std::sin(1.0 + 3 * i + 7 * j + 11 * k), std::cos(2.0 + 5 * i + 3 * j + 13 * k)};
}

SpinKMatrixMap matrices(const double shift)
{
    SpinKMatrixMap result;
    for (int k = 0; k < NK; ++k)
    {
        Matz& matrix = result[0][k] = Matz(N, N, MAJOR::COL);
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i)
                matrix(i, j) = 0.5 * (number(i, j, k) + std::conj(number(j, i, k))) + shift;
    }
    return result;
}

double difference(const SpinKMatrixMap& a, const SpinKMatrixMap& b)
{
    double result = 0.0;
    for (const auto& [k, matrix] : a.at(0))
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i)
                result = std::max(result, std::abs(matrix(i, j) - b.at(0).at(k)(i, j)));
    return result;
}

void test()
{
    MeanField full;
    full.set(1, NK, N, N, 1);
    for (int k = 0; k < NK; ++k)
    {
        ComplexMatrix& wfc = full.get_eigenvectors()[0][0][k];
        wfc.create(N, N);
        for (int band = 0; band < N; ++band)
        {
            full.get_eigenvals()[0](k, band) = band + 0.1 * k;
            full.get_weight()[0](k, band) = band < 2 ? 2.0 / NK : 0.0;
            for (int ao = 0; ao < N; ++ao) wfc(band, ao) = number(band, ao, k);
        }
    }
    const DistributedStates states(full);
    const std::vector<Vector3_Order<double>> kpoints{{0, 0, 0}, {0.5, 0, 0}}, no_kpoints;
    const std::vector<double> weights(NK, 1.0 / NK);
    const SpinKMatrixMap none, hamiltonian = matrices(1.0);
    const std::string file =
        "qsgw_checkpoint_np" + std::to_string(states.layout.comm().nprocs) + ".bin";

    // Write with one input, and read with another.
    const auto restart = [&](const double vxc_shift, const double energy_shift)
    {
        const auto context = [&](const MeanField& reference, const SpinKMatrixMap& vxc)
        {
            return CheckpointContext{states.layout, reference, nullptr, nullptr, kpoints,
                                     no_kpoints,    weights,   vxc,     none,    0,
                                     0,             0.0,       1.0,     4,       0};
        };
        const MeanField reference = states.distribute(full);
        const SpinKMatrixMap vxc = states.distribute(matrices(0.0));
        SpinKMatrixMap saved = states.distribute(hamiltonian), restored, no_band;
        IterationSummary summary;
        summary.iteration = 3;
        write_qsgw_checkpoint(file, context(reference, vxc), summary, reference, nullptr, saved,
                              none);

        MeanField changed = reference, live = reference;
        changed.get_eigenvals()[0](1, 2) += energy_shift;
        const SpinKMatrixMap changed_vxc = states.distribute(matrices(vxc_shift));
        const auto result = read_qsgw_checkpoint(file, context(changed, changed_vxc), live,
                                                 nullptr, restored, no_band);
        assert(result.iteration == 3);
        assert(difference(states.collect(restored), hamiltonian) == 0.0);
        const MeanField collected = states.collect(live);
        for (int k = 0; k < NK; ++k)
            for (int i = 0; i < N * N; ++i)
                assert(collected.find_wfc(0, 0, k)->c[i] == full.find_wfc(0, 0, k)->c[i]);
    };
    const auto rejected = [&](const double vxc_shift, const double energy_shift)
    {
        try
        {
            restart(vxc_shift, energy_shift);
        }
        catch (const std::runtime_error&)
        {
            return true;
        }
        return false;
    };
    // The roundoff of a derived Vxc depends on the process grid of the run.
    restart(0.0, 0.0);
    restart(1.0e-10, 0.0);
    assert(rejected(1.0e-6, 0.0));
    assert(rejected(0.0, 1.0e-10));
    states.layout.comm().barrier();
    if (states.layout.comm().is_root()) std::remove(file.c_str());
}

}  // namespace

int main(int argc, char** argv) { return librpa_test::run_mpi_test(argc, argv, test); }
