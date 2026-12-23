#include "hamiltonian_mixing.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "../../mpi/collective_stage.h"

namespace librpa_int
{
namespace qsgw
{
namespace
{

void require_matching_hamiltonians(const SpinKMatrixMap& input,
                                   const SpinKMatrixMap& output)
{
    if (input.empty() || input.size() != output.size())
        throw std::invalid_argument("QSGW Hamiltonian spin maps do not match");
    for (const auto& [spin, by_kpoint] : input)
    {
        const auto out_spin = output.find(spin);
        if (out_spin == output.end() ||
            by_kpoint.size() != out_spin->second.size())
            throw std::invalid_argument("QSGW Hamiltonian k-point maps do not match");
        for (const auto& [kpoint, value] : by_kpoint)
        {
            const auto out_k = out_spin->second.find(kpoint);
            if (out_k == out_spin->second.end() ||
                value.nr() != out_k->second.nr() ||
                value.nc() != out_k->second.nc() ||
                value.major() != out_k->second.major())
                throw std::invalid_argument("QSGW Hamiltonian matrix dimensions do not match");
        }
    }
}

} // namespace

SpinKHamiltonianResidual measure_spin_k_hamiltonian_residual(
    const MpiCommHandler& comm,
    const SpinKMatrixMap& output,
    const SpinKMatrixMap& input)
{
    double local_sum = 0.0, local_maximum = 0.0;
    collective_all_stage(comm, "QSGW Hamiltonian residual", [&]
    {
        require_matching_hamiltonians(input, output);
        for (const auto& [spin, by_kpoint] : input)
            for (const auto& [kpoint, value] : by_kpoint)
            {
                const Matz& target = output.at(spin).at(kpoint);
                for (std::size_t i = 0; i < value.size(); ++i)
                {
                    const double magnitude = std::abs(target.ptr()[i] - value.ptr()[i]);
                    local_sum += magnitude * magnitude;
                    local_maximum = std::max(local_maximum, magnitude);
                }
            }
        if (!std::isfinite(local_sum))
            throw std::invalid_argument("QSGW Hamiltonian residual is non-finite");
    });
    double square_sum = 0.0;
    SpinKHamiltonianResidual result;
    comm.allreduce(&local_sum, &square_sum, 1, MPI_SUM);
    comm.allreduce(&local_maximum, &result.maximum, 1, MPI_MAX);
    result.l2 = std::sqrt(square_sum);
    return result;
}

SpinKMatrixMap mix_spin_k_hamiltonian(
    const SpinKMatrixMap& input,
    const SpinKMatrixMap& output,
    const double beta)
{
    if (!(beta > 0.0 && beta <= 1.0))
        throw std::invalid_argument("QSGW mixing beta must be in (0, 1]");
    require_matching_hamiltonians(input, output);
    if (beta == 1.0) return output;
    SpinKMatrixMap result;
    for (const auto& [spin, by_kpoint] : input)
    {
        result[spin];
        for (const auto& [kpoint, value] : by_kpoint)
        {
            const Matz& target = output.at(spin).at(kpoint);
            // Matz copies share storage. Allocate a new matrix so the immutable
            // reference and the driver's current input cannot be changed here.
            Matz mixed(value.nr(), value.nc(), value.major());
            for (std::size_t i = 0; i < value.size(); ++i)
                mixed.ptr()[i] = value.ptr()[i] + beta * (target.ptr()[i] - value.ptr()[i]);
            result[spin][kpoint] = std::move(mixed);
        }
    }
    return result;
}

} // namespace qsgw
} // namespace librpa_int
