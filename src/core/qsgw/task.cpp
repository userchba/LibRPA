#include "task.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <iomanip>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>

#include "../../io/fs.h"
#include "../../io/global_io.h"
#include "../../mpi/collective_stage.h"
#include "../../utils/constants.h"
#include "../../utils/profiler.h"
#include "qp_diagnostics.h"
#include "band_remap.h"
#include "../hartree.h"
#include "../meanfield_mpi.h"
#include "band_output.h"
#include "checkpoint.h"
#include "convergence.h"
#include "correlation_potential.h"
#include "effective_hamiltonian.h"
#include "fixed_basis.h"
#include "hamiltonian_cut.h"
#include "hamiltonian_mixing.h"
#include "iteration_trace.h"
#include "occupation.h"
#include "projection_target.h"

namespace librpa_int::qsgw
{
namespace
{
using SigmaMatrixMap = SpinKFrequencyMatrixMap;
template <class T>
bool enabled(T value)
{
    return value == LIBRPA_SWITCH_ON;
}
void configure_coulomb_head(TaskContext& ds, const LibrpaOptions& opts, const TaskInput& input)
{
    if (enabled(opts.use_2d_dielectric))
    {
        const auto normalization =
            strict_2d_coulomb_head_normalization(ds.pbc, input.auxiliary_monopole_norm_squared);
        const double scale = std::max(normalization.inplane_area_bohr2, input.inplane_area_bohr2);
        if (!(input.inplane_area_bohr2 > 0.0) ||
            std::abs(normalization.inplane_area_bohr2 - input.inplane_area_bohr2) > 1.0e-10 * scale)
            throw LIBRPA_RUNTIME_ERROR(
                "Strict 2D Coulomb metadata area is inconsistent with the input lattice");
        global::lib_printf_root(
            "Strict 2D Coulomb normalization computed from reader-v1 metadata: "
            "area=%20.12e Bohr^2, multipole_norm_squared=%20.12e, "
            "A_lambda=%20.12e, PW_to_auxiliary_scale=%20.12e\n",
            normalization.inplane_area_bohr2, normalization.auxiliary_monopole_norm_squared,
            normalization.auxiliary_head_coefficient, normalization.pw_to_auxiliary_scale);
        ds.p_headwing->configure_strict_2d_coulomb_head(true,
                                                        input.auxiliary_monopole_norm_squared);
    }
    else
        ds.p_headwing->configure_strict_2d_coulomb_head(false);
}
class ScopedSigmaMatrixRetention
{
public:
    explicit ScopedSigmaMatrixRetention(bool& flag) : flag_(flag), original_(flag_)
    {
        flag_ = true;
    }

    ~ScopedSigmaMatrixRetention() noexcept { flag_ = original_; }

    ScopedSigmaMatrixRetention(const ScopedSigmaMatrixRetention&) = delete;
    ScopedSigmaMatrixRetention& operator=(const ScopedSigmaMatrixRetention&) = delete;

private:
    bool& flag_;
    bool original_;
};

class ScopedLegacyHeadOccupations
{
public:
    explicit ScopedLegacyHeadOccupations(MeanField& meanfield)
        : meanfield_(meanfield), live_weights_(meanfield.get_weight())
    {
        auto& weights = meanfield_.get_weight();
        for (const auto& spin_weights : weights)
        {
            if (spin_weights.nr != meanfield_.get_n_kpoints() ||
                spin_weights.nc != meanfield_.get_n_bands())
            {
                throw std::invalid_argument("QSGW head occupation matrix has an invalid shape");
            }
        }
        for (auto& spin_weights : weights)
        {
            for (int kpoint = 1; kpoint < spin_weights.nr; ++kpoint)
            {
                for (int band = 0; band < spin_weights.nc; ++band)
                    spin_weights(kpoint, band) = spin_weights(0, band);
            }
        }
    }

    ~ScopedLegacyHeadOccupations() noexcept { meanfield_.get_weight().swap(live_weights_); }

    ScopedLegacyHeadOccupations(const ScopedLegacyHeadOccupations&) = delete;
    ScopedLegacyHeadOccupations& operator=(const ScopedLegacyHeadOccupations&) = delete;

private:
    MeanField& meanfield_;
    std::vector<librpa_int::matrix> live_weights_;
};

using librpa_int::collective_all_stage;
using librpa_int::collective_root_stage;

std::string resolve_input_path(const std::string& base, const std::string& path)
{
    return librpa_int::is_absolute_path(path) ? path : librpa_int::join_path(base, path);
}

bool all_symmetry_routes(const LibrpaOptions& opts)
{
    return enabled(opts.use_symmetry_exx) && enabled(opts.use_symmetry_gw) &&
           enabled(opts.use_symmetry_rpa);
}

//! The SCF grid or the band path. Every rank has the blocks of its own k points.
struct StateMesh
{
    IterationChannel channel;
    const char* name;
    const StateLayout& layout;
    MeanField& live;
    const std::vector<Vector3_Order<double>>& kpoints;
    int first_hartree_k;

    const MeanField reference;
    const SpinKMatrixMap reference_hamiltonian;
    SpinKMatrixMap dft_vxc;

    // The current iteration. rotation is U in C_live = C_reference U.
    SpinKMatrixMap hamiltonian, rotation, delta_hartree, exchange;
    SigmaMatrixMap sigma;

    StateMesh(IterationChannel channel_in, const StateLayout& layout_in, MeanField& live_in,
              const std::vector<Vector3_Order<double>>& kpoints_in, int first_hartree_k_in)
        : channel(channel_in),
          name(channel_in == IterationChannel::Grid ? "grid" : "band"),
          layout(layout_in),
          live(live_in),
          kpoints(kpoints_in),
          first_hartree_k(first_hartree_k_in),
          reference(live_in),
          reference_hamiltonian(build_reference_hamiltonian(layout_in, live_in))
    {
    }

    int n_spins() const { return reference.get_n_spins(); }
    //! State 0 is the uncut DFT Hamiltonian. The cut applies from the first update.
    const SpinKMatrixMap& entering_hamiltonian(const int state) const
    {
        return state == 0 ? reference_hamiltonian : hamiltonian;
    }
    //! Take the matrices that EXX and G0W0 projected on the reference states.
    void take_self_energy(const Exx& exx, const G0W0& g0w0)
    {
        collective_all_stage(layout.comm(), std::string("QSGW ") + name + " self-energy",
                             [&]
                             {
                                 exchange.clear();
                                 sigma.clear();
                                 for (int spin = 0; spin < n_spins(); ++spin)
                                     for (const int k : layout.grid.kpoints_local())
                                     {
                                         exchange[spin][k] = exx.exx_KS.at(spin).at(k);
                                         sigma[spin][k] = g0w0.sigc_is_ik_f_KS.at(spin).at(k);
                                     }
                                 layout.check(exchange, n_spins(), "QSGW EXX");
                             });
    }
};

void validate_qsgw_reference(const TaskContext& dataset, const StateLayout& layout,
                             const StateLayout* band_layout, const LibrpaOptions& opts)
{
    const auto& mf = dataset.mf;
    const int n_spins = mf.get_n_spins(), n_spinor = mf.get_n_spinor(), n_aos = mf.get_n_aos();
    validate_projection_target(layout, mf, dataset.pbc.kfrac_list, n_spins, n_spinor, n_aos,
                               "grid");
    if (dataset.pbc.kfrac_list.size() < dataset.pbc.kfrac_list_full.size() &&
        (!all_symmetry_routes(opts) || !dataset.symmetry_context.available ||
         dataset.symmetry_context.kstars.size() != dataset.pbc.kfrac_list.size() ||
         dataset.symmetry_context.count_kstar_members() != dataset.pbc.kfrac_list_full.size()))
        throw std::invalid_argument(
            "QSGW symmetry-reduced SCF input requires complete EXX/GW/RPA k-star restoration");
    if (band_layout)
    {
        if (mf.get_n_bands() != n_aos * n_spinor ||
            dataset.mf_band.get_n_bands() != n_aos * n_spinor)
            throw std::invalid_argument(
                "QSGW fixed-basis band rotation requires complete square grid and band references");
        validate_projection_target(*band_layout, dataset.mf_band, dataset.kfrac_band_list, n_spins,
                                   n_spinor, n_aos, "band");
    }
}

CorrelationPotentialSettings correlation_settings(const LibrpaOptions& options)
{
    CorrelationPotentialSettings settings;
    settings.mode = CorrelationPotentialMode::ModeB;
    settings.anacon_method = options.anacon_method;
    settings.anacon_ridge_lambda = options.anacon_ridge_lambda;
    settings.anacon_ridge_den_weight = options.anacon_ridge_den_weight;
    settings.anacon_aaa_tolerance = options.anacon_aaa_tolerance;
    settings.n_params_anacon = options.n_params_anacon;
    settings.n_params_anacon_resample = options.n_params_anacon_resample < 0
                                            ? options.n_params_anacon
                                            : options.n_params_anacon_resample;
    return settings;
}

//! Text of the matrix trace. Its functions are collective. Rank 0 receives one
//! complete matrix at a time and keeps only the text.
class MatrixTrace
{
public:
    std::ostringstream text;

    explicit MatrixTrace(const bool enabled) : enabled_(enabled)
    {
        if (enabled_) write_matrix_trace_header(text);
    }

    template <typename Write>
    void write(const MpiCommHandler& comm, const Write& function)
    {
        if (enabled_) collective_root_stage(comm, "QSGW matrix trace", function);
    }

    void matrices(const StateMesh& mesh, const int iteration, const std::string& component,
                  const SpinKMatrixMap& matrices)
    {
        if (!enabled_) return;
        for (int spin = 0; spin < mesh.n_spins(); ++spin)
            for (int k = 0; k < mesh.layout.n_kpoints(); ++k)
                matrix(mesh, iteration, component, spin, k, mesh.layout.gather(matrices, spin, k));
    }

    void sigma(const StateMesh& mesh, const int iteration, const std::vector<double>& frequencies)
    {
        if (!enabled_) return;
        for (int spin = 0; spin < mesh.n_spins(); ++spin)
            for (int k = 0; k < mesh.layout.n_kpoints(); ++k)
            {
                SpinKFrequencyMatrixMap complete;
                for (const double frequency : frequencies)
                    complete[spin][k][frequency] = mesh.layout.gather(
                        mesh.layout.grid.owns_kpoint(k)
                            ? mesh.sigma.at(spin).at(k).at(frequency).ptr()
                            : nullptr,
                        mesh.layout.states, k);
                write(mesh.layout.comm(),
                      [&]
                      {
                          write_frequency_matrix_component_trace(text, iteration, mesh.channel,
                                                                 "sigma_c_iw", complete);
                      });
            }
    }

    //! Wave functions [state, AO] and occupations.
    void states(const StateMesh& mesh, const int iteration, const MeanField& mf)
    {
        if (!enabled_) return;
        for (int spinor = 0; spinor < mf.get_n_spinor(); ++spinor)
            for (int spin = 0; spin < mf.get_n_spins(); ++spin)
                for (int k = 0; k < mf.get_n_kpoints(); ++k)
                    matrix(mesh, iteration, "wfc_spinor" + std::to_string(spinor), spin, k,
                           row_major_transpose(mesh.layout.gather(mf, spin, spinor, k)));
        write(mesh.layout.comm(),
              [&] { write_occupation_trace(text, iteration, mesh.channel, mf); });
    }

    void velocity(const StateMesh& mesh, const int iteration, const DistributedVelocity& v)
    {
        if (!enabled_) return;
        for (int axis = 0; axis < 3; ++axis)
            for (int spin = 0; spin < mesh.n_spins(); ++spin)
                for (int k = 0; k < mesh.layout.n_kpoints(); ++k)
                    matrix(mesh, iteration, "head_velocity_" + std::to_string(axis), spin, k,
                           row_major_transpose(mesh.layout.gather(
                               mesh.layout.grid.owns_kpoint(k) ? v.blocks[spin][k][axis].c
                                                               : nullptr,
                               v.pairs, k)));
    }

private:
    static Matz row_major_transpose(const Matz& m)
    {
        return Matz(m.nc(), m.nr(), m.ptr(), MAJOR::ROW);
    }

    void matrix(const StateMesh& mesh, const int iteration, const std::string& component,
                const int spin, const int k, const Matz& complete)
    {
        write(mesh.layout.comm(),
              [&]
              {
                  write_matrix_component_trace(text, iteration, mesh.channel, component,
                                               {{spin, {{k, complete}}}});
              });
    }

    bool enabled_;
};

// The matrices are already available for QSGW. Rotate to the entering
// eigenframe and reuse G0W0 continuation/roots without a second GW build.
// Collective. The text is written on rank 0.
void write_qsgw_qp_state(std::ostream& output, const int state_index, const int update,
                         const StateMesh& mesh, const TFGrids& tfg,
                         const std::vector<double>& kpoint_weights, const LibrpaOptions& options,
                         const TaskControls& controls,
                         const std::function<void(OutputKind, const std::string&, int, int)>& emit)
{
    const auto& live = mesh.live;
    const auto& layout = mesh.layout;
    const int low = std::max(0, controls.i_state_low);
    const int high = std::min(live.get_n_states(), controls.i_state_high);
    const int n = high - low, nk = live.get_n_kpoints(), ns = live.get_n_spins();
    if (n <= 0) return;
    const auto frequencies = tfg.get_freq_nodes();
    const int nfreq = static_cast<int>(frequencies.size());
    std::vector<int> iks(nk);
    std::iota(iks.begin(), iks.end(), 0);
    std::vector<double> potential(ns * nk * n), exx(potential.size());
    std::vector<cplxdb> diagonal(potential.size() * nfreq);
    const auto static_subtraction = build_qp_static_subtraction(
        layout, mesh.entering_hamiltonian(state_index), mesh.reference_hamiltonian, mesh.dft_vxc,
        controls.qsgw_update_hartree ? &mesh.delta_hartree : nullptr);
    for (int spin = 0; spin < ns; ++spin)
        for (const int kpoint : layout.grid.kpoints_local())
        {
            const auto& u = mesh.rotation.at(spin).at(kpoint);
            const auto vstatic =
                layout.rotated_diagonal(u, static_subtraction.at(spin).at(kpoint));
            const auto sigx = layout.rotated_diagonal(u, mesh.exchange.at(spin).at(kpoint));
            std::vector<std::vector<cplxdb>> sigc;
            for (const double frequency : frequencies)
                sigc.push_back(
                    layout.rotated_diagonal(u, mesh.sigma.at(spin).at(kpoint).at(frequency)));
            // Every rank of the k-point group has the diagonals.
            if (!layout.grid.comm_blacs_h.is_root()) continue;
            const std::size_t first = static_cast<std::size_t>(spin * nk + kpoint) * n;
            for (int i = 0; i < n; ++i)
            {
                potential[first + i] = vstatic[low + i].real();
                exx[first + i] = sigx[low + i].real();
                for (int f = 0; f < nfreq; ++f) diagonal[first * nfreq + f * n + i] = sigc[f][low + i];
            }
        }
    const auto& comm = layout.comm();
    comm.allreduce(MPI_IN_PLACE, potential.data(), static_cast<int>(potential.size()), MPI_SUM);
    comm.allreduce(MPI_IN_PLACE, exx.data(), static_cast<int>(exx.size()), MPI_SUM);
    comm.allreduce(MPI_IN_PLACE, diagonal.data(), static_cast<int>(diagonal.size()), MPI_SUM);
    const auto write = [&]
    {
        std::vector<double> real(potential.size()), imag(potential.size()), eqp(potential.size());
        std::vector<int> info(potential.size());
        solve_qsgw_qpe_diagonal(live, tfg, options, diagonal, iks, nk, iks.data(), low, n,
                                potential.data(), exx.data(), real.data(), imag.data(), eqp.data(),
                                "QSGW entering-state G0W0", info.data());
        const bool grid = mesh.channel == IterationChannel::Grid;
        for (int spin = 0; spin < ns; ++spin)
            for (int kpoint = 0; kpoint < nk; ++kpoint)
                for (int band = low; band < high; ++band)
                {
                    const int i = (spin * nk + kpoint) * n + band - low;
                    const auto& k = mesh.kpoints.at(kpoint);
                    const double weighted_occupation = live.get_weight().at(spin)(kpoint, band);
                    const double occupation =
                        grid ? occupation_number_from_kpoint_weight(weighted_occupation,
                                                                    kpoint_weights.at(kpoint))
                             : weighted_occupation * nk;
                    output << state_index << ',' << update << ',' << mesh.name << ',' << spin + 1
                           << ',' << kpoint + 1 << ',' << k.x << ',' << k.y << ',' << k.z << ','
                           << band + 1 << ',' << occupation << ','
                           << live.get_eigenvals().at(spin)(kpoint, band) * HA2EV << ','
                           << potential[i] * HA2EV << ',' << exx[i] * HA2EV << ','
                           << real[i] * HA2EV << ',' << imag[i] * HA2EV << ',' << eqp[i] * HA2EV
                           << ',' << info[i] << '\n';
                }
        output.flush();
        if (!output) throw LIBRPA_RUNTIME_ERROR("Cannot write QSGW quasiparticle output");
        // Use the ordinary G0W0 writers, including their energy/occupation units
        // and selected-state layout. The iteration is encoded in the filename.
        std::vector<librpa_int::matrix> vstatic_diagonal(ns);
        std::vector<cplxdb> correlation(potential.size());
        for (int spin = 0; spin < ns; ++spin)
        {
            vstatic_diagonal[spin].create(nk, live.get_n_states());
            vstatic_diagonal[spin].zero_out();
            for (int kpoint = 0; kpoint < nk; ++kpoint)
                for (int band = low; band < high; ++band)
                {
                    const int i = (spin * nk + kpoint) * n + band - low;
                    vstatic_diagonal[spin](kpoint, band) = potential[i];
                    correlation[i] = cplxdb(real[i], imag[i]);
                }
        }
        if (grid)
        {
            std::ostringstream table;
            write_energy_qp(table, live, mesh.kpoints, {}, vstatic_diagonal, exx, correlation, nk,
                            low, n, kpoint_weights);
            emit(OutputKind::EnergyQp, table.str(), update, 0);
        }
        else
            for (int spin = 0; spin < ns; ++spin)
            {
                std::ostringstream table;
                write_gw_band_spin_table(table, live, mesh.kpoints, vstatic_diagonal, exx,
                                         correlation, spin, low, n);
                emit(OutputKind::GwBand, table.str(), update, spin);
            }
    };
    collective_root_stage(comm, "QSGW entering-state QP equation", write);
}

}  // namespace
Task::Task(std::shared_ptr<TaskContext> ds, const LibrpaOptions& opts, TaskControls controls)
    : dataset_(std::move(ds)), options_(opts), controls_(std::move(controls))
{
}
void Task::set_input(TaskInput input)
{
    if (ran_) throw LIBRPA_RUNTIME_ERROR("Cannot replace input after a QSGW run");
    input_set_ = false;
    input_ = std::move(input);
    const bool current_hr =
        enabled(options_.replace_w_head) &&
        (options_.option_dielect_func == 3 || options_.option_dielect_func == 4) &&
        controls_.qsgw_headwing_velocity == "current_hr";
    if ((controls_.qsgw_export_hamiltonian_for_pyatb || current_hr) && !input_.native_operators)
        throw LIBRPA_INVALID_ARGUMENT(
            "QSGW HR export/current-HR velocity requires native H/S/r operators");
    double normalization[2]{input_.inplane_area_bohr2, input_.auxiliary_monopole_norm_squared};
    dataset_->comm_h.bcast(normalization, 2, 0);
    input_.inplane_area_bohr2 = normalization[0];
    input_.auxiliary_monopole_norm_squared = normalization[1];
    if (controls_.qsgw_update_hartree)
    {
#if !defined(LIBRPA_LIBRI_HAS_HARTREE) && !defined(LIBRPA_USE_LIBGDLA)
        throw LIBRPA_INVALID_ARGUMENT(
            "QSGW Hartree feedback requires LibRI Hartree support");
#else
        const auto& comm = dataset_->comm_h;
        const auto& aux =
            enabled(options_.use_shrink_abfs) ? dataset_->basis_aux_shrink : dataset_->basis_aux;
        collective_root_stage(
            comm, "QSGW Hartree input",
            [&]
            {
                if (!input_.hartree_coulomb_q0 || !input_.hartree_cs_raw ||
                    input_.hartree_cs_raw->data_libri.empty())
                    throw LIBRPA_INVALID_ARGUMENT(
                        "QSGW Hartree requires a dedicated G0=0 q0 metric and unwrapped Cs on "
                        "root");
                const auto& v = *input_.hartree_coulomb_q0;
                if (v.nr() != static_cast<int>(aux.nb_total) || v.nc() != v.nr())
                    throw LIBRPA_INVALID_ARGUMENT(
                        "QSGW Hartree metric does not match the selected auxiliary basis");
                for (const auto& row : input_.hartree_cs_raw->data_libri)
                    for (const auto& entry : row.second)
                    {
                        const auto& t = entry.second;
                        if (row.first < 0 || row.first >= static_cast<int>(aux.n_atoms) ||
                            entry.first.first < 0 ||
                            entry.first.first >= static_cast<int>(aux.n_atoms) ||
                            t.shape.size() != 3 || !t.data ||
                            t.shape[0] != aux.get_atom_nb(row.first) ||
                            t.shape[1] != dataset_->basis_wfc.get_atom_nb(row.first) ||
                            t.shape[2] != dataset_->basis_wfc.get_atom_nb(entry.first.first) ||
                            t.data->size() != t.shape[0] * t.shape[1] * t.shape[2])
                            throw LIBRPA_INVALID_ARGUMENT(
                                "QSGW Hartree raw Cs has an incompatible tensor");
                    }
            });
        const int naux = static_cast<int>(aux.nb_total);
        Matz metric(naux, naux, MAJOR::ROW);
        if (comm.is_root())
            for (int i = 0; i != naux; ++i)
                for (int j = 0; j != naux; ++j) metric(i, j) = (*input_.hartree_coulomb_q0)(i, j);
        comm.bcast(metric.ptr(), metric.size(), 0);
        input_.hartree_coulomb_q0 = std::move(metric);
        using RawBlock = std::tuple<int, libri_types<int, int>::TAC, RI::Tensor<double>>;
        std::vector<RawBlock> source;
        if (comm.is_root())
            for (const auto& i : input_.hartree_cs_raw->data_libri)
                for (const auto& jr : i.second) source.emplace_back(i.first, jr.first, jr.second);
        int count = static_cast<int>(source.size());
        comm.bcast(&count, 1, 0);
        if (!comm.is_root()) input_.hartree_cs_raw.emplace();
        input_.hartree_cs_raw->use_libri = true;
        for (int block = 0; block != count; ++block)
        {
            int header[8]{};
            if (comm.is_root())
            {
                const auto& key = std::get<1>(source[block]);
                const auto& tensor = std::get<2>(source[block]);
                header[0] = std::get<0>(source[block]);
                header[1] = key.first;
                for (int d = 0; d != 3; ++d) header[2 + d] = key.second[d];
                for (int d = 0; d != 3; ++d) header[5 + d] = static_cast<int>(tensor.shape[d]);
            }
            comm.bcast(header, 8, 0);
            RI::Tensor<double> tensor({static_cast<std::size_t>(header[5]),
                                       static_cast<std::size_t>(header[6]),
                                       static_cast<std::size_t>(header[7])});
            if (comm.is_root())
                std::copy(std::get<2>(source[block]).ptr(),
                          std::get<2>(source[block]).ptr() + tensor.data->size(), tensor.ptr());
            comm.bcast(tensor.ptr(), tensor.data->size(), 0);
            if (!comm.is_root())
                input_.hartree_cs_raw
                    ->data_libri[header[0]][{header[1], {header[2], header[3], header[4]}}] =
                    std::move(tensor);
        }
#endif
    }
    input_set_ = true;
}
void Task::set_output(std::function<void(const TaskOutput&)> sink) { sink_ = std::move(sink); }
void Task::set_extension(std::shared_ptr<TaskExtension> extension)
{
    if (ran_) throw LIBRPA_RUNTIME_ERROR("Cannot attach a companion after a QSGW run");
    extension_ = std::move(extension);
}
void Task::output_text(OutputKind kind, const std::string& text, int iteration, int spin,
                       bool append) const
{
    if (sink_ && !text.empty()) sink_({kind, iteration, spin, append, text});
}
void Task::output_hamiltonian(OutputKind kind, const AoHamiltonian& hamiltonian,
                              const std::vector<Vector3_Order<int>>& support, int iteration,
                              int spin) const
{
    const int n_blocks = static_cast<int>(support.size());
    for (int i = 0; i < n_blocks; ++i)
    {
        const Matz block = hamiltonian.block(spin, support[i]);
        collective_root_stage(
            dataset_->comm_h, "QSGW Hamiltonian output",
            [&]
            {
                if (sink_)
                    sink_({kind, iteration, spin, false, {}, &block, support[i], i, n_blocks});
            });
    }
}
void Task::prepare()
{
    if (prepared_) return;
    const auto& opts = options_;
    const bool update_head = enabled(opts.replace_w_head) &&
                             (opts.option_dielect_func == 3 || opts.option_dielect_func == 4);
    if (enabled(opts.replace_w_head) && !update_head)
    {
        throw LIBRPA_RUNTIME_ERROR("QSGW analytic head/wing requires option_dielect_func = 3 or 4");
    }

    const auto& dataset = dataset_;
    dataset->distribute_eigenvectors();
    if (dataset->pbc.kfrac_list.size() < dataset->pbc.kfrac_list_full.size() &&
        (controls_.expand_ibz || controls_.qsgw_export_hamiltonian_for_pyatb ||
         controls_.qsgw_update_hartree ||
         (update_head && controls_.qsgw_headwing_velocity == "current_hr")))
    {
        if (!all_symmetry_routes(opts))
            throw LIBRPA_RUNTIME_ERROR("QSGW IBZ expansion requires EXX/GW/RPA symmetry");
        collective_all_stage(dataset->comm_h, "QSGW IBZ source symmetry",
                             [&] { dataset->initialize_symmetry(true); });
        const MeanField& source = ibz_.emplace(dataset->comm_h.comm, dataset->mf).reference;
        const SymmetryContext symmetry = dataset->symmetry_context;
        dataset->invalidate_compute_objects();
        dataset->mf = MeanField{};
        dataset->initialize_scf_dimension(
            source.get_n_spins(), static_cast<int>(dataset->pbc.kfrac_list_full.size()),
            source.get_n_bands(), source.get_n_aos(), source.get_n_spinor());
        auto full = expand_symmetry_meanfield(
            ibz_->grids.layout(), source,
            StateLayout(dataset->blacs_h, dataset->scfk_blacs_ctxt, dataset->desc_wfc_kb),
            dataset->basis_wfc, dataset->pbc, symmetry);
        dataset->mf = std::move(full.meanfield);
        ibz_->source_k = std::move(full.source_k);
        ibz_->antiunitary = std::move(full.antiunitary);
        const int nk = dataset->mf.get_n_kpoints();
        // Keep the producer's representative Coulomb grid and star weights.
        // Only the live KS grid becomes full; P0 and W may still use q stars.
        auto& pbc = dataset->pbc;
        pbc.klist = pbc.klist_full;
        pbc.kfrac_list = pbc.kfrac_list_full;
        pbc.weight_k.assign(nk, 1.0 / nk);
        pbc.k_to_kfull.resize(nk);
        std::iota(pbc.k_to_kfull.begin(), pbc.k_to_kfull.end(), 0);
        pbc.kfull_to_k = pbc.k_to_kfull;
        pbc.kfull_to_k_relation.assign(nk, KFullToKRelation::DIRECT);
        global::lib_printf_root(
            "QSGW: expanded %d paired IBZ source states to %d full-grid states; "
            "no eigenproblem was solved\n",
            source.get_n_kpoints(), nk);
    }
    if (update_head && controls_.qsgw_headwing_velocity == "current_hr")
    {
        const auto& mf = dataset->mf;
        if ((mf.get_n_spinor() != 1 && mf.get_n_spinor() != 2) ||
            (mf.get_n_spinor() == 2 && mf.get_n_spins() != 1) ||
            mf.get_n_bands() != mf.get_n_aos() * mf.get_n_spinor())
            throw LIBRPA_RUNTIME_ERROR(
                "QSGW current-HR velocity requires a complete scalar or two-spinor AO basis; "
                "SOC has one physical spin channel");
        if (dataset->pbc.kfrac_list.size() != dataset->pbc.kfrac_list_full.size() ||
            mf.get_n_kpoints() != dataset->pbc.get_n_cells_bvk())
            throw LIBRPA_RUNTIME_ERROR(
                "QSGW current-HR velocity requires the complete full-BZ SCF mesh; "
                "IBZ velocity sewing is unsupported");
    }
    if (controls_.qsgw_update_hartree)
    {
        collective_all_stage(
            dataset->comm_h, "QSGW Hartree geometry and Fourier convention",
            [&]
            {
                if (enabled(opts.use_2d_dielectric))
                    throw LIBRPA_INVALID_ARGUMENT(
                        "QSGW Hartree requires a bare three-dimensional Coulomb metric");
                if (dataset->basis_convention.bloch_ratom != 0)
                    throw LIBRPA_INVALID_ARGUMENT(
                        "QSGW Hartree requires the native RI translation convention and "
                        "atom-position phase 0");
                const auto& pbc = dataset->pbc;
                const int nk = dataset->mf.get_n_kpoints();
                std::size_t mesh_size = 1;
                for (int period : pbc.period_array)
                {
                    if (period <= 0 || nk <= 0 || mesh_size > static_cast<std::size_t>(nk) / period)
                        throw LIBRPA_INVALID_ARGUMENT(
                            "QSGW Hartree requires a complete regular full-BZ SCF mesh");
                    mesh_size *= period;
                }
                if (mesh_size != static_cast<std::size_t>(nk) || pbc.klist.size() != mesh_size ||
                    pbc.kfrac_list.size() != mesh_size || pbc.kfrac_list_full.size() != mesh_size)
                    throw LIBRPA_INVALID_ARGUMENT(
                        "QSGW Hartree requires a complete regular full-BZ SCF mesh");
                const bool has_gamma =
                    std::any_of(pbc.klist.begin(), pbc.klist.end(),
                                [](const auto& k) { return k.norm() < 1.0e-10; });
                if (!has_gamma)
                    throw LIBRPA_INVALID_ARGUMENT(
                        "QSGW Hartree currently requires a Gamma-containing SCF mesh");
                std::set<std::array<int, 3>> residues;
                for (const auto& k : pbc.kfrac_list)
                {
                    const std::array<double, 3> fraction{k.x, k.y, k.z};
                    std::array<int, 3> residue{};
                    for (int d = 0; d != 3; ++d)
                    {
                        const double index = fraction[d] * pbc.period_array[d];
                        if (!std::isfinite(index) ||
                            std::abs(index) > std::numeric_limits<int>::max() ||
                            std::abs(index - std::round(index)) > 1.0e-8)
                            throw LIBRPA_INVALID_ARGUMENT(
                                "QSGW Hartree requires an unshifted regular SCF mesh");
                        const int integer = static_cast<int>(std::round(index));
                        residue[d] = integer % pbc.period_array[d];
                        if (residue[d] < 0) residue[d] += pbc.period_array[d];
                    }
                    if (!residues.insert(residue).second)
                        throw LIBRPA_INVALID_ARGUMENT(
                            "QSGW Hartree SCF mesh contains equivalent duplicate k points");
                }
            });
    }
    if (!uses_libri_layout(opts.parallel_routing) &&
        opts.parallel_routing != LIBRPA_ROUTING_AUTO)
    {
        throw LIBRPA_RUNTIME_ERROR("QSGW requires parallel_routing=libri or auto");
    }
    prepared_ = true;
}


void Task::run()
{
    if (ran_) throw LIBRPA_RUNTIME_ERROR("A QSGW task can run only once");
    prepare();
    if (!input_set_) throw LIBRPA_RUNTIME_ERROR("QSGW numerical input is missing");
    ran_ = true;
    using namespace librpa_int::global;
    const auto& dataset = dataset_;
    const auto& opts = options_;
    const auto& comm = dataset->comm_h;
    const bool compute_band = dataset->mf_band.get_n_kpoints() > 0;
    const bool update_head = enabled(opts.replace_w_head) &&
                             (opts.option_dielect_func == 3 || opts.option_dielect_func == 4);
    const bool update_wing = update_head && opts.option_dielect_func == 3;
    const std::string& velocity_mode = controls_.qsgw_headwing_velocity;
    const bool live_hamiltonian_velocity = update_head && velocity_mode == "current_hr";
    const auto emit = [&](OutputKind kind, const std::string& text, int iteration, int spin)
    { output_text(kind, text, iteration, spin); };
    profiler.start("qsgw", "QSGW fixed-basis self-consistent calculation");
    const StateLayout grid_layout(dataset->blacs_h, dataset->scfk_blacs_ctxt, dataset->desc_wfc_kb);
    std::optional<StateLayout> band_layout;
    if (compute_band)
    {
        dataset->distribute_band_eigenvectors();
        band_layout.emplace(dataset->blacs_h, dataset->bandk_blacs_ctxt, dataset->desc_band_wfc_kb);
    }
    if (dataset->pbc.kfrac_list.size() < dataset->pbc.kfrac_list_full.size() &&
        all_symmetry_routes(opts))
        collective_all_stage(comm, "QSGW symmetry context",
                             [&] { dataset->initialize_symmetry(true); });
    validate_qsgw_reference(*dataset, grid_layout, band_layout ? &*band_layout : nullptr, opts);

    StateMesh grid(IterationChannel::Grid, grid_layout, dataset->mf, dataset->pbc.kfrac_list, 0);
    std::optional<StateMesh> band;
    std::vector<StateMesh*> meshes{&grid};
    if (compute_band)
    {
        dataset->mf_band.get_efermi() = grid.reference.get_efermi();
        band.emplace(IterationChannel::Band, *band_layout, dataset->mf_band,
                     dataset->kfrac_band_list, grid.reference.get_n_kpoints());
        meshes.push_back(&*band);
    }
    // Capture the DFT density before checkpoint restoration or any live update.
    // Each matrix owns separate storage; subsequent signed differences never mutate it.
    const auto hartree_reference_density =
        controls_.qsgw_update_hartree ? dataset->build_hartree_density() : std::vector<Matz>{};
    // Use the full SCF mesh as well as the loaded count: one IBZ representative
    // of a multi-k mesh must not enter the single-k supercell branch.
    const bool single_kpoint =
        grid.reference.get_n_kpoints() == 1 && dataset->pbc.get_n_cells_bvk() == 1;
    const std::string effective_mixer = single_kpoint ? controls_.qsgw_mixer : "none";
    const double mixing_beta = effective_mixer == "linear" ? controls_.qsgw_mixing_beta : 1.0;
    lib_printf_root(
        "QSGW mixing from SCF input: loaded_kpoints=%d mesh=%dx%dx%d requested=%s effective=%s "
        "beta=%.8f\n",
        grid.reference.get_n_kpoints(), dataset->pbc.period.x, dataset->pbc.period.y,
        dataset->pbc.period.z, controls_.qsgw_mixer.c_str(), effective_mixer.c_str(), mixing_beta);
    const double electron_count = physical_electron_count(grid.reference, dataset->pbc.weight_k);
    const OccupationResult initial_occupations =
        analyze_qsgw_occupations(grid.reference, dataset->pbc.weight_k, electron_count);

    DistributedVelocity reference_velocity;
    if (update_head && !live_hamiltonian_velocity)
    {
        if (dataset->native_velocity.empty())
            throw LIBRPA_RUNTIME_ERROR("QSGW head/wing requires the reference velocity matrix");
        reference_velocity =
            dataset->native_velocity.pairs.ictxt() == grid.layout.states.ictxt()
                ? dataset->native_velocity
                : redistribute_velocity(dataset->native_velocity, dataset->blacs_h,
                                        &dataset->scfk_blacs_ctxt);
        if (controls_.interband_velocity)
        {
            prepare_interband_velocity(grid.layout, reference_velocity);
            if (!dataset->p_headwing)
                throw LIBRPA_RUNTIME_ERROR("QSGW reference velocity frame is unavailable");
            align_velocity_to_reference(grid.layout, dataset->p_headwing->get_meanfield_df(),
                                        grid.reference, reference_velocity);
        }
    }

    if (ibz_)
    {
        const auto source_layout = ibz_->grids.layout();
        const auto source_vxc = prepare_vxc_in_fixed_state_basis(source_layout, input_.vxc,
                                                                 input_.vxc_basis, ibz_->reference);
        const auto& states = grid.layout.states;
        const int n = grid.layout.n_states();
        for (int spin = 0; spin < grid.n_spins(); ++spin)
            for (int k = 0; k < grid.layout.n_kpoints(); ++k)
            {
                const int source_k = ibz_->source_k[k];
                const bool source = source_layout.grid.owns_kpoint(source_k);
                const bool target = grid.layout.grid.owns_kpoint(k);
                Matz block(target ? states.m_loc() : 0, target ? states.n_loc() : 0, MAJOR::COL);
                redistribute_matrix(n, n, source ? source_vxc.at(spin).at(source_k).ptr() : nullptr,
                                    source ? &source_layout.states : nullptr, block.ptr(),
                                    target ? &states : nullptr, dataset->blacs_h.ictxt);
                if (!target) continue;
                if (ibz_->antiunitary[k])
                    for (std::size_t i = 0; i < block.size(); ++i)
                        block.ptr()[i] = std::conj(block.ptr()[i]);
                grid.dft_vxc[spin][k] = std::move(block);
            }
    }
    else
        grid.dft_vxc = prepare_vxc_in_fixed_state_basis(grid.layout, input_.vxc, input_.vxc_basis,
                                                        grid.reference);
    if (band)
        band->dft_vxc = prepare_vxc_in_fixed_state_basis(band->layout, input_.vxc_band,
                                                         input_.vxc_basis, band->reference);
    input_.vxc.clear();
    input_.vxc_band.clear();

    HamiltonianCutOptions cut_options;
    cut_options.unoccupied_keep = controls_.qsgw_unoccupied_keep;
    cut_options.mode = hamiltonian_cut_mode_from_int(controls_.qsgw_cut_mode);
    cut_options.shift_ha = controls_.qsgw_cut_shift_ha;
    const auto cut = [&](const StateMesh& mesh, const SpinKMatrixMap& hamiltonian)
    {
        return apply_hamiltonian_cut(mesh.layout, hamiltonian, mesh.reference_hamiltonian,
                                     mesh.live, cut_options);
    };
    for (auto* mesh : meshes) mesh->hamiltonian = cut(*mesh, mesh->reference_hamiltonian);

    const auto hartree_remap =
        controls_.qsgw_update_hartree
            ? build_qsgw_band_bvk_remap(dataset->atoms, dataset->pbc, opts.option_bvk_remap)
            : AtomPairBvKRemap<atom_t>{};
    const SpinKMatrixMap no_matrices;
    const CheckpointContext checkpoint_context{
        grid.layout,
        grid.reference,
        band ? &band->layout : nullptr,
        band ? &band->reference : nullptr,
        dataset->pbc.kfrac_list,
        dataset->kfrac_band_list,
        dataset->pbc.weight_k,
        grid.dft_vxc,
        band ? band->dft_vxc : no_matrices,
        controls_.qsgw_cut_mode,
        controls_.qsgw_unoccupied_keep,
        controls_.qsgw_cut_shift_ha,
        mixing_beta,
        opts.nfreq,
        update_head ? opts.option_dielect_func : 0,
        velocity_mode,
        input_.native_operators ? &*input_.native_operators : nullptr,
        &reference_velocity,
        &dataset->pbc.period,
        &dataset->pbc.latvec,
        controls_.qsgw_update_hartree ? &*input_.hartree_coulomb_q0 : nullptr,
        controls_.qsgw_update_hartree ? &*input_.hartree_cs_raw : nullptr,
        opts.option_bvk_remap,
        controls_.qsgw_update_hartree ? &hartree_remap : nullptr};
    int starting_iteration = 0;
    IterationSummary starting_summary;
    starting_summary.fermi_energy_ev = grid.reference.get_efermi() * HA2EV;
    starting_summary.gap_ev = initial_occupations.gap * HA2EV;
    starting_summary.electron_count = initial_occupations.electron_count;
    starting_summary.beta = mixing_beta;
    SpinKMatrixMap no_band_hamiltonian;
    if (controls_.qsgw_restart_file != "none")
    {
        starting_summary = read_qsgw_checkpoint(controls_.qsgw_restart_file, checkpoint_context,
                                                grid.live, band ? &band->live : nullptr,
                                                grid.hamiltonian,
                                                band ? band->hamiltonian : no_band_hamiltonian);
        starting_iteration = starting_summary.iteration;
        if (starting_iteration >= controls_.qsgw_max_iter)
            throw LIBRPA_RUNTIME_ERROR(
                "qsgw_max_iter must exceed the checkpoint's completed iteration");
        lib_printf_root("QSGW restored completed iteration %d from %s\n", starting_iteration,
                        controls_.qsgw_restart_file.c_str());
        if (band) dataset->is_band_calc_done = true;
    }
    for (auto* mesh : meshes)
        mesh->rotation = reference_basis_rotation(mesh->layout, mesh->live, mesh->reference);

    std::map<int, Matz> delta_hartree_ao;
    double density_delta_frobenius = 0.0;
    std::vector<Vector3_Order<double>> hartree_kpoints = grid.kpoints;
    if (band)
        hartree_kpoints.insert(hartree_kpoints.end(), band->kpoints.begin(), band->kpoints.end());
    const auto evaluate_hartree = [&]
    {
        if (!controls_.qsgw_update_hartree) return;
        auto density = dataset->build_hartree_density();
        double norm2 = 0.0;
        for (std::size_t k = 0; k != density.size(); ++k)
            for (std::size_t n = 0; n != density[k].size(); ++n)
            {
                density[k].ptr()[n] -= hartree_reference_density[k].ptr()[n];
                norm2 += std::norm(density[k].ptr()[n]);
            }
        density_delta_frobenius = std::sqrt(norm2);
        Cs_LRI unique_cs;
        unique_cs.use_libri = true;
        if (comm.is_root()) unique_cs = *input_.hartree_cs_raw;
        const auto& aux =
            enabled(opts.use_shrink_abfs) ? dataset->basis_aux_shrink : dataset->basis_aux;
        delta_hartree_ao = compute_hartree_ao_k(
            dataset->basis_wfc, aux, unique_cs, *input_.hartree_coulomb_q0, dataset->pbc, density,
            comm, &hartree_kpoints, hartree_remap, opts.parallel_routing, enabled(opts.use_gpu));
        for (auto* mesh : meshes)
            mesh->delta_hartree = project_spatial_operator(
                mesh->layout,
                [&](const int k) -> const Matz&
                { return delta_hartree_ao.at(mesh->first_hartree_k + k); },
                mesh->reference);
    };

    MatrixTrace matrix_trace(controls_.qsgw_write_iteration_matrices);
    const auto report_hartree = [&](int state, const char* phase)
    {
        if (!controls_.qsgw_update_hartree) return;
        std::ostringstream out;
        out << std::scientific << std::setprecision(17);
        const double electrons = physical_electron_count(grid.live, dataset->pbc.weight_k);
        const auto write_matrix =
            [&](const StateMesh& mesh, const int spin, const int k, const Matz& matrix)
        {
            const auto& ao = delta_hartree_ao.at(mesh.first_hartree_k + k);
            double am = 0, af = 0, km = 0, kf = 0, kd = 0;
            for (std::size_t n = 0; n != ao.size(); ++n)
            {
                am = std::max(am, std::abs(ao.ptr()[n]));
                af += std::norm(ao.ptr()[n]);
            }
            for (int i = 0; i != matrix.nr(); ++i)
                for (int j = 0; j != matrix.nc(); ++j)
                {
                    km = std::max(km, std::abs(matrix(i, j)));
                    kf += std::norm(matrix(i, j));
                    if (i == j) kd = std::max(kd, std::abs(matrix(i, j)));
                }
            af = std::sqrt(af);
            kf = std::sqrt(kf);
            const auto row = [&](const char* kind, int i, int j, cplxdb z)
            {
                out << state << ',' << phase << ',' << mesh.name << ',' << spin + 1 << ',' << k + 1
                    << ',' << kind << ',' << i << ',' << j << ',' << z.real() << ',' << z.imag()
                    << ',' << z.real() * HA2EV << ',' << z.imag() * HA2EV << ',' << am << ',' << af
                    << ',' << km << ',' << kf << ',' << kd << ',' << am * HA2EV << ','
                    << af * HA2EV << ',' << km * HA2EV << ',' << kf * HA2EV << ',' << kd * HA2EV
                    << ',' << electrons << ',' << density_delta_frobenius << '\n';
            };
            row("summary", 0, 0, 0.0);
            if (mesh.channel == IterationChannel::Band)
            {
                for (int i = 0; i != matrix.nr(); ++i)
                    row("ks_diagonal", i + 1, i + 1, matrix(i, i));
                return;
            }
            for (int i = 0; i != ao.nr(); ++i)
                for (int j = 0; j != ao.nc(); ++j) row("ao", i + 1, j + 1, ao(i, j));
            for (int i = 0; i != matrix.nr(); ++i)
                for (int j = 0; j != matrix.nc(); ++j) row("ks", i + 1, j + 1, matrix(i, j));
        };
        for (const auto* mesh : meshes)
            for (int spin = 0; spin < mesh->n_spins(); ++spin)
                for (int k = 0; k < mesh->layout.n_kpoints(); ++k)
                {
                    const Matz matrix = mesh->layout.gather(mesh->delta_hartree, spin, k);
                    if (comm.is_root()) write_matrix(*mesh, spin, k, matrix);
                }
        collective_root_stage(comm, "QSGW Delta Hartree output",
                              [&] { output_text(OutputKind::Hartree, out.str(), state, 0, true); });
        for (const auto* mesh : meshes)
            matrix_trace.matrices(*mesh, state, std::string("delta_vh_") + phase,
                                  mesh->delta_hartree);
    };

    // Text of rank 0.
    std::ostringstream trace, eigenvalue_trace, qp_output;
    const auto write_eigenvalues = [&](int iteration)
    {
        for (const auto* mesh : meshes)
            write_eigenvalue_trace(eigenvalue_trace, iteration, mesh->channel, mesh->live,
                                   mesh->kpoints);
    };
    const auto flush_traces = [&](bool append)
    {
        output_text(OutputKind::Iterations, trace.str(), 0, 0, append);
        output_text(OutputKind::Eigenvalues, eigenvalue_trace.str(), 0, 0, append);
        output_text(OutputKind::Matrices, matrix_trace.text.str(), 0, 0, append);
        if (controls_.qsgw_output_qp)
            output_text(OutputKind::Quasiparticles, qp_output.str(), 0, 0, append);
        trace.str("");
        eigenvalue_trace.str("");
        matrix_trace.text.str("");
        qp_output.str("");
    };
    for (const auto* mesh : meshes)
    {
        matrix_trace.matrices(*mesh, 0, "h0", mesh->reference_hamiltonian);
        matrix_trace.matrices(*mesh, 0, "vxc_dft", mesh->dft_vxc);
        matrix_trace.states(*mesh, 0, mesh->reference);
    }
    if (starting_iteration > 0)
        for (const auto* mesh : meshes)
        {
            matrix_trace.matrices(*mesh, starting_iteration, "mixed_h", mesh->hamiltonian);
            matrix_trace.states(*mesh, starting_iteration, mesh->live);
        }
    collective_root_stage(
        comm, "QSGW initial output",
        [&]
        {
            if (controls_.qsgw_update_hartree)
                output_text(
                    OutputKind::Hartree,
                    "state_index,phase,channel,spin,kpoint,kind,row,column,re_Ha,im_Ha,re_eV,im_eV,"
                    "ao_max_Ha,ao_frobenius_Ha,ks_max_Ha,ks_frobenius_Ha,ks_max_diagonal_Ha,"
                    "ao_max_eV,ao_frobenius_eV,ks_max_eV,ks_frobenius_eV,ks_max_diagonal_eV,"
                    "electrons,density_delta_frobenius\n");
            qp_output << "state_index,gw_update,channel,spin,kpoint,kx,ky,kz,band,occupation,"
                         "e0_eV,vstatic_eV,sigma_x_eV,re_sigma_c_effective_eV,im_sigma_c_eV,"
                         "eqp_eV,solver_info\n"
                      << std::scientific << std::setprecision(17);
            write_iteration_summary_header(trace);
            write_eigenvalue_trace_header(eigenvalue_trace);
            write_iteration_summary(trace, starting_summary);
            write_eigenvalues(starting_iteration);
            flush_traces(false);
        });

    bool converged = false;
    int completed_iterations = starting_iteration;
    std::optional<AoHamiltonian> ao_hamiltonian;
    if (controls_.qsgw_export_hamiltonian_for_pyatb || live_hamiltonian_velocity)
        ao_hamiltonian.emplace(grid.layout, grid.reference, *input_.native_operators, dataset->pbc);
    // Real-space form of the Hamiltonian of a completed state, for the export and
    // for the velocity of the next update.
    const auto update_ao_hamiltonian = [&](const int state)
    {
        if (!ao_hamiltonian) return;
        ao_hamiltonian->set(grid.entering_hamiltonian(state));
        if (!controls_.qsgw_export_hamiltonian_for_pyatb) return;
        for (int spin = 0; spin < grid.n_spins(); ++spin)
        {
            // PyATB needs one list of R for H, S and r.
            const auto& operators = *input_.native_operators;
            const auto hamiltonian_support = ao_hamiltonian->support(spin);
            std::set<Vector3_Order<int>> support(hamiltonian_support.begin(),
                                                 hamiltonian_support.end());
            for (const auto* other : {&operators.overlap, &operators.position[0],
                                      &operators.position[1], &operators.position[2]})
                support.insert(other->translations.begin(), other->translations.end());
            output_hamiltonian(OutputKind::Hamiltonian, *ao_hamiltonian,
                               {support.begin(), support.end()}, state, spin);
        }
        lib_printf_root("QSGW HR iteration %d: full complex Ry, metric %.8e FT_Ha %.8e\n", state,
                        ao_hamiltonian->reference_metric, ao_hamiltonian->fourier_roundtrip_ha);
    };
    // Validate export inputs before the first GW build and retain the actual
    // entering state. Fresh iteration 0 is PBE; a restart keeps its saved index.
    update_ao_hamiltonian(starting_iteration);
    if (extension_)
    {
        if (opts.read_sigc_mat_rf == LIBRPA_SWITCH_ON)
            throw LIBRPA_RUNTIME_ERROR("QSGW numerical companions require the live response");
        extension_->initialize(*dataset, opts, starting_iteration);
        if (starting_iteration > 0)
            extension_->read_checkpoint(*dataset, controls_.qsgw_restart_file, starting_iteration);
    }
    const auto set_live_velocity = [&](const int iteration)
    {
        if (!live_hamiltonian_velocity)
        {
            dataset->native_velocity = reference_velocity;
            if (velocity_mode == "rotate_reference")
                rotate_velocity(grid.layout, grid.rotation, dataset->native_velocity);
            return;
        }
        auto result =
            ao_hamiltonian->velocity(grid.live, controls_.qsgw_write_iteration_matrices);
        dataset->native_velocity = std::move(result.velocity);
        lib_printf_root(
            "QSGW update %d current-HR velocity: metric %.8e live_metric %.8e "
            "frame_Ha %.8e FT_Ha %.8e\n",
            iteration, ao_hamiltonian->reference_metric, result.residuals[0], result.residuals[1],
            ao_hamiltonian->fourier_roundtrip_ha);
    };
    // The final response-only state needs its velocity in the numerical trace, so
    // a frozen-state standalone calculation can reproduce U. It has no W.
    const auto prepare_optical_state = [&](const int iteration, const bool response_only)
    {
        if (enabled(opts.use_symmetry_exx) || enabled(opts.use_symmetry_gw) ||
            enabled(opts.use_symmetry_rpa))
        {
            collective_all_stage(comm, "QSGW live symmetry context",
                                 [&] { dataset->initialize_symmetry(true); });
            validate_live_symmetry_state(grid.layout, grid.live, dataset->basis_wfc, dataset->pbc,
                                         dataset->symmetry_context, ibz_.has_value());
        }
        if (!update_head) return;
        set_live_velocity(iteration);
        dataset->p_headwing.reset();
        if (!response_only)
        {
            dataset->initialize_tfgrids(opts);
            // Legacy option-4 head reused the first k-point occupation row.
            // Preserve it only for the unchanged reference-entries map.
            if (velocity_mode == "reference")
            {
                ScopedLegacyHeadOccupations legacy_head_occupations(dataset->mf);
                dataset->initialize_headwing(opts, false);
            }
            else
                dataset->initialize_headwing(opts, update_wing);
            // The analytic object is replaced every update. Reapply the fixed producer
            // normalization while retaining its live eigenpairs, velocity and frequencies.
            collective_all_stage(comm, "QSGW head/wing Coulomb normalization",
                                 [&] { configure_coulomb_head(*dataset, opts, input_); });
            if (update_wing && (!dataset->p_headwing || !dataset->p_headwing->has_wing()))
                throw LIBRPA_RUNTIME_ERROR("QSGW analytic wing was not rebuilt for the live state");
        }
        if (!controls_.qsgw_write_iteration_matrices || velocity_mode == "reference") return;
        if (live_hamiltonian_velocity && !response_only)
            for (int spin = 0; spin < grid.n_spins(); ++spin)
                output_hamiltonian(OutputKind::HeadHamiltonian, *ao_hamiltonian,
                                   ao_hamiltonian->support(spin), iteration, spin);
        matrix_trace.velocity(grid, iteration, dataset->native_velocity);
        if (response_only) return;
        const auto& frequencies = dataset->p_headwing->get_frequency_nodes();
        for (const auto& [name, tensors] :
             std::vector<std::pair<std::string, const std::vector<Matz>*>>{
                 {"head_tensor", &dataset->p_headwing->get_head_tensors()},
                 {"wing_auxiliary", &dataset->p_headwing->get_wing_auxiliary()}})
            matrix_trace.write(comm,
                               [&, &name = name, tensors = tensors]
                               {
                                   SpinKFrequencyMatrixMap matrices;
                                   for (std::size_t i = 0; i < tensors->size(); ++i)
                                       matrices[0][0][frequencies.at(i)] = tensors->at(i);
                                   write_frequency_matrix_component_trace(
                                       matrix_trace.text, iteration, IterationChannel::Grid, name,
                                       matrices);
                               });
    };
    evaluate_hartree();
    for (int iteration = starting_iteration + 1; iteration <= controls_.qsgw_max_iter; ++iteration)
    {
        completed_iterations = iteration;
        const int entering_state = iteration - 1;
        const EigenvalueSnapshot previous = eigenvalue_snapshot(dataset->mf);
        report_hartree(entering_state, "entering");
        dataset->invalidate_compute_objects();
        prepare_optical_state(iteration, false);
        ResponseObserver response;
        if (extension_ && extension_->wants_response(entering_state))
            response = [&](const Chi0QMap& p0)
            { extension_->evaluate_response(*dataset, opts, p0, entering_state, iteration); };
        dataset->build_sigma(opts, response);
        if (!dataset->p_exx || !dataset->p_g0w0)
            throw LIBRPA_RUNTIME_ERROR("QSGW failed to build live EXX/Sigma real-space objects");
        if (update_head && !dataset->p_headwing)
            throw LIBRPA_RUNTIME_ERROR(
                "QSGW head-only object was not rebuilt on the live frequency grid");

        {
            // The upstream projection path uses the output flag as its
            // full-matrix retention gate. Restore it before leaving this
            // scope so QSGW does not change the user-facing output setting.
            ScopedSigmaMatrixRetention retain_sigma_matrices(
                dataset->p_g0w0->output_sigc_ks_mat_kf);
            ScopedReferenceEigenvectors fixed_basis_projection(dataset->mf, grid.reference);
            dataset->p_exx->build_KS_kgrid_blacs(dataset->blacs_h, enabled(opts.use_gpu));
            dataset->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(dataset->blacs_h,
                                                              enabled(opts.use_gpu));
        }
        grid.take_self_energy(*dataset->p_exx, *dataset->p_g0w0);
        if (band)
        {
            dataset->p_exx->reset_kspace();
            dataset->p_g0w0->reset_kspace();
            const auto bvk_remap =
                build_qsgw_band_bvk_remap(dataset->atoms, dataset->pbc, opts.option_bvk_remap);
            ScopedSigmaMatrixRetention retain_sigma_matrices(
                dataset->p_g0w0->output_sigc_ks_mat_kf);
            dataset->p_exx->build_KS_band_blacs(band->reference.get_eigenvectors(),
                                                dataset->kfrac_band_list, bvk_remap,
                                                dataset->blacs_h, enabled(opts.use_gpu));
            dataset->p_g0w0->build_sigc_matrix_KS_band_blacs(
                band->reference.get_eigenvectors(), dataset->kfrac_band_list, bvk_remap,
                dataset->blacs_h, enabled(opts.use_gpu));
            band->take_self_energy(*dataset->p_exx, *dataset->p_g0w0);
        }

        if (controls_.qsgw_output_qp)
        {
            for (const auto* mesh : meshes)
                write_qsgw_qp_state(qp_output, entering_state, iteration, *mesh, dataset->tfg,
                                    dataset->pbc.weight_k, opts, controls_, emit);
            collective_root_stage(
                comm, "QSGW quasiparticle output",
                [&] { output_text(OutputKind::Quasiparticles, qp_output.str(), 0, 0, true); });
            qp_output.str("");
        }

        const std::vector<double> frequencies = dataset->tfg.get_freq_nodes();
        SpinKHamiltonianResidual residual;
        for (auto* mesh : meshes)
        {
            const SpinKMatrixMap correlation = build_qsgw_correlation_potential(
                mesh->layout, mesh->live, frequencies, mesh->sigma, correlation_settings(opts));
            const SpinKMatrixMap raw =
                cut(*mesh, assemble_effective_hamiltonian(
                               mesh->layout, mesh->reference_hamiltonian, mesh->dft_vxc,
                               mesh->exchange, correlation,
                               controls_.qsgw_update_hartree ? &mesh->delta_hartree : nullptr));
            if (mesh == &grid)
            {
                residual = measure_spin_k_hamiltonian_residual(comm, raw, mesh->hamiltonian);
                matrix_trace.sigma(*mesh, iteration, frequencies);
            }
            mesh->sigma.clear();
            mesh->hamiltonian =
                cut(*mesh, mix_spin_k_hamiltonian(mesh->hamiltonian, raw, mixing_beta));
            matrix_trace.matrices(*mesh, iteration, "exx", mesh->exchange);
            matrix_trace.matrices(*mesh, iteration, "vc", correlation);
            matrix_trace.matrices(*mesh, iteration, "raw_h", raw);
            matrix_trace.matrices(*mesh, iteration, "mixed_h", mesh->hamiltonian);
        }
        // Export the exact mixed/post-cut operator about to be diagonalized.
        // AO reconstruction uses the immutable initial coefficients, so the
        // eigenpairs produced below are not needed for this output.
        update_ao_hamiltonian(iteration);
        for (auto* mesh : meshes)
            mesh->rotation = diagonalize_in_reference_basis(
                mesh->layout, mesh->live, mesh->reference, mesh->hamiltonian,
                opts.eigensolver_method);
        const OccupationResult occupations = update_qsgw_occupations(
            dataset->mf, grid.reference, dataset->pbc.weight_k, electron_count);
        if (band)
        {
            dataset->is_band_calc_done = true;
            dataset->mf_band.get_efermi() = occupations.chemical_potential;
        }
        // Evaluate the density-induced operator even on the last requested update.
        // This is a Hartree contraction only; it does not perform another GW build.
        evaluate_hartree();
        report_hartree(iteration, "updated");
        // Tracking is cheap and independent of the requested U-output interval.
        // The saved parent belongs to this updated state, also on restart.
        if (extension_) extension_->state_updated(*dataset, iteration);

        IterationSummary summary;
        summary.iteration = iteration;
        summary.maximum_eigenvalue_change_ev = max_eigenvalue_change(dataset->mf, previous) * HA2EV;
        summary.residual_l2_ha = residual.l2;
        summary.residual_max_ha = residual.maximum;
        summary.fermi_energy_ev = occupations.chemical_potential * HA2EV;
        summary.gap_ev = occupations.gap * HA2EV;
        summary.electron_count = occupations.electron_count;
        int converged_flag = qsgw_iteration_converged(iteration, controls_.qsgw_min_iter,
                                                      summary.maximum_eigenvalue_change_ev,
                                                      controls_.qsgw_convergence_tolerance_ev);
        comm.bcast(&converged_flag, 1, 0);
        converged = summary.converged = converged_flag != 0;
        summary.beta = mixing_beta;
        if (controls_.qsgw_checkpoint_file != "none")
        {
            const auto checkpoint_file =
                resolve_input_path(opts.output_dir, controls_.qsgw_checkpoint_file);
            write_qsgw_checkpoint(checkpoint_file, checkpoint_context, summary, grid.live,
                                  band ? &band->live : nullptr, grid.hamiltonian,
                                  band ? band->hamiltonian : no_band_hamiltonian);
            if (extension_)
                collective_root_stage(
                    comm, "QSGW companion checkpoint",
                    [&] { extension_->write_checkpoint(*dataset, checkpoint_file, iteration); });
        }
        std::vector<matrix> band_h0, band_vxc, band_exchange;
        if (band)
        {
            band_h0 = band->layout.real_diagonals(band->reference_hamiltonian, band->n_spins());
            band_vxc = band->layout.real_diagonals(band->dft_vxc, band->n_spins());
            band_exchange = band->layout.real_diagonals(band->exchange, band->n_spins());
        }
        for (const auto* mesh : meshes)
        {
            matrix_trace.matrices(*mesh, iteration, "rotation_u", mesh->rotation);
            matrix_trace.states(*mesh, iteration, mesh->live);
        }
        collective_root_stage(
            comm, "QSGW reporting",
            [&]
            {
                write_iteration_summary(trace, summary);
                write_eigenvalues(iteration);
                for (int spin = 0; band && spin < band->n_spins(); ++spin)
                {
                    std::ostringstream ks_output, exx_output, qsgw_output;
                    write_qsgw_band_spin_tables(ks_output, exx_output, qsgw_output, band->live,
                                                band->reference, band->kpoints, band_h0, band_vxc,
                                                band_exchange, spin,
                                                occupations.chemical_potential);
                    output_text(OutputKind::KsBand, ks_output.str(), iteration, spin);
                    output_text(OutputKind::ExxBand, exx_output.str(), iteration, spin);
                    output_text(OutputKind::QsgwBand, qsgw_output.str(), iteration, spin);
                }
                flush_traces(true);
                lib_printf("QSGW iteration %d: max_delta=% .8e eV gap=% .8f eV mixer=%s%s\n",
                           iteration, summary.maximum_eigenvalue_change_ev, summary.gap_ev,
                           effective_mixer.c_str(), converged ? ", converged" : "");
            });
        if (converged) break;
    }

    if (extension_)
    {
        prepare_optical_state(completed_iterations + 1, true);
        extension_->evaluate_final(*dataset, opts, completed_iterations);
        collective_root_stage(comm, "QSGW final numerical trace", [&] { flush_traces(true); });
    }

    if (!converged && comm.is_root())
        lib_printf(LIBRPA_VERBOSE_WARN, "QSGW reached qsgw_max_iter=%d without convergence\n",
                   controls_.qsgw_max_iter);
    lib_printf_root("QSGW completed iterations: %d\n", completed_iterations);
    profiler.stop("qsgw");
}
}  // namespace librpa_int::qsgw
