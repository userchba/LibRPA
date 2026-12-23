#include "headwing_velocity.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

#include "../../math/scalapack_connector.h"
#include "../../mpi/collective_stage.h"
#include "../../utils/constants.h"

namespace librpa_int::qsgw
{
namespace
{

// std::max drops a NaN, so report it as infinity.
double largest(const Matz &matrix)
{
    double result = 0.0;
    for (std::size_t i = 0; i < matrix.size(); ++i)
    {
        const double value = std::abs(matrix.ptr()[i]);
        if (!std::isfinite(value)) return std::numeric_limits<double>::infinity();
        result = std::max(result, value);
    }
    return result;
}

void subtract_diagonal(const ArrayDesc &states, Matz &matrix, const std::vector<double> &diagonal)
{
    for (int j = 0; j < matrix.nc(); ++j)
    {
        const int state = states.indx_l2g_c(j), i = states.indx_g2l_r(state);
        if (i >= 0) matrix(i, j) -= diagonal[state];
    }
}

std::vector<int> images(const int index, const int size)
{
    if (size % 2 == 0 && index == size / 2) return {-size / 2, size / 2};
    return {index <= size / 2 ? index : index - size};
}

std::vector<std::array<int, 3>> mesh_indices(const PeriodicBoundaryData &pbc, const int nk)
{
    const auto &period = pbc.period;
    const std::array<int, 3> sizes{period.x, period.y, period.z};
    if (*std::min_element(sizes.begin(), sizes.end()) <= 0 ||
        nk != sizes[0] * sizes[1] * sizes[2] || static_cast<int>(pbc.kfrac_list.size()) != nk)
        throw std::invalid_argument(
            "QSGW Hamiltonian reconstruction requires a complete unshifted BvK mesh");
    std::vector<std::array<int, 3>> result;
    for (const auto &k : pbc.kfrac_list)
    {
        const std::array<double, 3> fractional{k.x, k.y, k.z};
        std::array<int, 3> index{};
        for (int a = 0; a < 3; ++a)
        {
            const double x = fractional[a] * sizes[a];
            if (!(std::abs(x - std::round(x)) <= 1e-6))
                throw std::invalid_argument(
                    "QSGW Hamiltonian reconstruction mesh is shifted or nonuniform");
            index[a] = (static_cast<int>(std::llround(x)) % sizes[a] + sizes[a]) % sizes[a];
        }
        result.push_back(index);
    }
    if (std::set<std::array<int, 3>>(result.begin(), result.end()).size() != result.size())
        throw std::invalid_argument(
            "QSGW Hamiltonian reconstruction mesh contains duplicate points");
    return result;
}

}  // namespace

AoHamiltonian::AoHamiltonian(const StateLayout &layout, const MeanField &reference,
                             const NativeOperators &operators, const PeriodicBoundaryData &pbc)
    : layout_(layout),
      reference_(reference),
      operators_(operators),
      pbc_(pbc),
      grids_(layout.comm(), layout.world, &layout.grid, layout.n_kpoints())
{
    const int nk = layout.n_kpoints(), n_spinor = reference.get_n_spinor();
    collective_all_stage(
        layout.comm(), "QSGW native operators",
        [&]
        {
            layout.check(reference, "QSGW Hamiltonian reconstruction");
            if (operators.dimension != layout.n_states() ||
                operators.dimension != reference.get_n_aos() * n_spinor)
                throw std::invalid_argument(
                    "QSGW live velocity needs the complete square AO reference");
            if (static_cast<int>(operators.hamiltonian.size()) != reference.get_n_spins())
                throw std::invalid_argument(
                    "QSGW native DFT Hamiltonian spin-channel count differs");
            for (const auto &hamiltonian : operators.hamiltonian)
                if (hamiltonian.translations.empty())
                    throw std::invalid_argument(
                        "QSGW native DFT Hamiltonian has an empty spin model");
            mesh_ = mesh_indices(pbc, nk);
        });
    double residual = 0.0;
    for (const auto &hamiltonian : operators.hamiltonian)
    {
        native_blocks_.emplace_back(hamiltonian, operators.dimension, layout.comm());
        residual = std::max(residual,
                            BlochOperator(layout.comm(), grids_, layout.states, hamiltonian.view(),
                                          Completion::AntiHermitian, n_spinor)
                                .largest_element());
    }
    if (!(layout.maximum(residual) <= 1e-9))
        throw std::runtime_error("QSGW native DFT Hamiltonian violates H(R)=H(-R)^dagger");

    const auto &period = pbc.period;
    for (int ix = 0; ix < period.x; ++ix)
        for (int iy = 0; iy < period.y; ++iy)
            for (int iz = 0; iz < period.z; ++iz)
            {
                const auto xs = images(ix, period.x), ys = images(iy, period.y),
                           zs = images(iz, period.z);
                for (const int x : xs)
                    for (const int y : ys)
                        for (const int z : zs)
                            images_.push_back({{x, y, z}, 1.0 / (xs.size() * ys.size() * zs.size())});
            }
    for (int derivative = -1; derivative < 3; ++derivative)
        for (int ix = 0; ix < period.x; ++ix)
            for (int iy = 0; iy < period.y; ++iy)
                for (int iz = 0; iz < period.z; ++iz)
                {
                    const Vector3_Order<double> q(double(ix) / period.x, double(iy) / period.y,
                                                  double(iz) / period.z);
                    cplxdb value = 0.0;
                    for (const auto &[r, weight] : images_)
                        value += weight * bloch_weight(q, r, pbc.latvec, derivative);
                    kernel_[derivative + 1].push_back(value / static_cast<double>(nk));
                }
}

void AoHamiltonian::set(const SpinKMatrixMap &current)
{
    const int n = layout_.n_states(), n_spins = reference_.get_n_spins();
    const auto &comm = layout_.comm();
    const auto &states = layout_.states;
    collective_all_stage(comm, "QSGW Hamiltonian reconstruction input",
                         [&] { layout_.check(current, n_spins, "QSGW Hamiltonian"); });
    const auto distribute = [&](const SparseOperator &input, const Completion completion)
    {
        return BlochOperator(comm, grids_, states, input.view(), completion,
                             reference_.get_n_spinor());
    };
    const auto overlap = distribute(operators_.overlap, Completion::Hermitian);
    std::vector<BlochOperator> native;
    for (const auto &hamiltonian : operators_.hamiltonian)
        native.push_back(distribute(hamiltonian, Completion::None));

    // Metric, H_DFT against the reference eigenvalues, Fourier round trip.
    double residuals[3]{};
    delta_.clear();
    for (int spin = 0; spin < n_spins; ++spin) delta_[spin];
    for (int i = 0; i < grids_.n_rounds(); ++i)
    {
        const auto round = grids_.round(i);
        const int k = round[grids_.group];
        const auto s = overlap.sum(round, pbc_);
        for (int spin = 0; spin < n_spins; ++spin)
        {
            const auto h_dft = native[spin].sum(round, pbc_);
            if (k < 0) continue;
            const Matz u = load_frame(reference_, spin, k, comm, layout_.grid.blacs_h, &layout_.wfc,
                                      states);
            const Matz su = layout_.multiply('N', s, 'N', u);
            Matz metric = layout_.multiply('C', u, 'N', su);
            Matz error = metric.copy();
            subtract_diagonal(states, error, std::vector<double>(n, 1.0));
            residuals[0] = std::max(residuals[0], largest(error));

            Matz frame = layout_.multiply('C', u, 'N', layout_.multiply('N', h_dft, 'N', u));
            const double *energies = &reference_.get_eigenvals()[spin](k, 0);
            subtract_diagonal(states, frame, std::vector<double>(energies, energies + n));
            residuals[1] = std::max(residuals[1], largest(frame));

            // The exported U satisfies the metric gate, not U^dagger S U = I exactly.
            // S U h U^dagger S would project back as M h M and amplify small export
            // errors by high eigenvalues. The dual frame gives U^dagger H_AO U = h.
            // Factorize the near-identity metric M, not the ill-conditioned U.
            Matz dual = layout_.adjoint(su);  // becomes D^dagger = M^{-1} (S U)^dagger
            int info = 0;
            ScalapackConnector::ppotrf_f('U', n, metric.ptr(), 1, 1, states.desc, info);
            if (info == 0)
                ScalapackConnector::ppotrs_f('U', n, n, metric.ptr(), 1, 1, states.desc, dual.ptr(),
                                             1, 1, states.desc, info);
            if (info != 0) residuals[0] = std::numeric_limits<double>::infinity();
            const Matz h_dual = layout_.multiply('N', current.at(spin).at(k), 'N', dual);
            Matz delta = layout_.multiply('C', dual, 'N', h_dual);
            delta -= h_dft;
            delta_[spin][k] = std::move(delta);
        }
    }
    for (int i = 0; i < grids_.n_rounds(); ++i)
        for (int spin = 0; spin < n_spins; ++spin)
        {
            const auto round = grids_.round(i);
            Matz restored = correction(spin, round, -1);
            const int k = round[grids_.group];
            if (k < 0) continue;
            restored -= delta_[spin][k];
            residuals[2] = std::max(residuals[2], largest(restored));
        }
    MPI_Allreduce(MPI_IN_PLACE, residuals, 3, MPI_DOUBLE, MPI_MAX, comm.comm);
    reference_metric = residuals[0];
    fourier_roundtrip_ha = residuals[2];
    if (residuals[1] > 1e-4 / HA2EV)
        throw std::runtime_error(
            "QSGW native DFT Hamiltonian does not match the immutable reference on the mesh");
    if (residuals[0] > 1e-6 || residuals[2] > 1e-9)
    {
        std::ostringstream message;
        message << std::scientific
                << "QSGW Hamiltonian reconstruction check failed: reference_metric=" << residuals[0]
                << " FT_Ha=" << residuals[2];
        throw std::runtime_error(message.str());
    }
}

template <typename Weight>
Matz AoHamiltonian::reduce(const int spin, const int target_group, const Weight &weight) const
{
    Matz sum(layout_.states.m_loc(), layout_.states.n_loc(), MAJOR::COL);
    for (const auto &by_k : delta_.at(spin))
    {
        const cplxdb factor = weight(by_k.first);
        const cplxdb *delta = by_k.second.ptr();
#pragma omp parallel for schedule(static)
        for (std::size_t i = 0; i < sum.size(); ++i) sum.ptr()[i] += factor * delta[i];
    }
    const bool target = grids_.group == target_group;
    grids_.across->reduce(target ? MPI_IN_PLACE : sum.ptr(), sum.ptr(),
                          static_cast<int>(sum.size()), target_group, MPI_SUM);
    return target ? sum : Matz();
}

Matz AoHamiltonian::correction(const int spin, const std::vector<int> &kpoints,
                               const int derivative) const
{
    const std::array<int, 3> sizes{pbc_.period.x, pbc_.period.y, pbc_.period.z};
    Matz result;
    for (int group = 0; group < grids_.n_groups(); ++group)
    {
        if (kpoints[group] < 0) continue;
        const auto &target = mesh_[kpoints[group]];
        const auto weight = [&](const int k)
        {
            int index = 0;
            for (int a = 0; a < 3; ++a)
                index = index * sizes[a] + (target[a] - mesh_[k][a] + sizes[a]) % sizes[a];
            return kernel_[derivative + 1][index];
        };
        Matz sum = reduce(spin, group, weight);
        if (group == grids_.group) result = std::move(sum);
    }
    return result;
}

NativeVelocityResult AoHamiltonian::velocity(const MeanField &live, const bool all_pairs) const
{
    std::vector<LibrpaLocalizedEntries> hamiltonian;
    for (const auto &spin : operators_.hamiltonian) hamiltonian.push_back(spin.view());
    LibrpaDistributedVelocityInput input{};
    input.dimension = operators_.dimension;
    input.n_spins = static_cast<int>(hamiltonian.size());
    input.hamiltonian = hamiltonian.data();
    input.overlap = operators_.overlap.view();
    for (int axis = 0; axis < 3; ++axis) input.position[axis] = operators_.position[axis].view();
    return build_native_velocity(live, pbc_, layout_.comm(), layout_.world, &layout_.grid,
                                 &layout_.wfc, input, all_pairs,
                                 [this](const int spin, const std::vector<int> &kpoints,
                                        const int derivative)
                                 { return correction(spin, kpoints, derivative); });
}

std::vector<Vector3_Order<int>> AoHamiltonian::support(const int spin) const
{
    const auto &native = operators_.hamiltonian[spin].translations;
    std::set<Vector3_Order<int>> result(native.begin(), native.end());
    for (const auto &[r, weight] : images_) result.insert(r);
    return {result.begin(), result.end()};
}

Matz AoHamiltonian::block(const int spin, const Vector3_Order<int> &r) const
{
    Matz result = native_blocks_[spin](r);
    const auto image = std::find_if(images_.begin(), images_.end(),
                                    [&](const auto &candidate) { return candidate.first == r; });
    if (image == images_.end()) return result;
    const double scale = image->second / layout_.n_kpoints();
    const Matz local = reduce(spin, 0, [&](const int k)
                              { return scale * std::conj(bloch_weight(pbc_.kfrac_list[k], r,
                                                                      pbc_.latvec)); });
    const Matz delta = layout_.gather(grids_.group == 0 ? local.ptr() : nullptr, layout_.states,
                                      grids_.kpoints[0][0]);
    // The state layout stacks the spinor components, and the input interleaves them.
    const int nao = reference_.get_n_aos(), n_spinor = reference_.get_n_spinor();
    const auto input_index = [&](const int i) { return i % nao * n_spinor + i / nao; };
    for (int j = 0; j < delta.nc(); ++j)
        for (int i = 0; i < delta.nr(); ++i) result(input_index(i), input_index(j)) += delta(i, j);
    return result;
}

}  // namespace librpa_int::qsgw
