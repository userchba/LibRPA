#include <exception>
#include <fstream>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "../../src/io/fs.h"
#include "../../src/io/global_io.h"
#include "../../src/mpi/collective_stage.h"
#include "../driver.h"
#include "../qsgw/vxc_io.h"
#include "../read_data.h"
#include "../reader/distributed_csr.h"
#include "../reader/localized_operator_io.h"
#include "../reader_2d_coulomb_head.h"
#include "../task.h"
#include "crpa.h"
#include "librpa_input.h"
#include "librpa_compute.h"

namespace
{
using namespace librpa_int;
std::string input_path(const std::string& base, const std::string& filename)
{
    return is_absolute_path(filename) ? filename : join_path(base, filename);
}
std::vector<LibrpaQsgwMatrix> matrix_views(const librpa::reader::VxcMatrices& matrices)
{
    std::vector<LibrpaQsgwMatrix> result;
    for (const auto& [spin, ks] : matrices)
        for (const auto& [k, matrix] : ks)
        {
            if (matrix.nr() != matrix.nc()) throw std::runtime_error("QSGW Vxc must be square");
            result.push_back({spin, k, matrix.nr(), matrix.major() == MAJOR::ROW,
                              reinterpret_cast<const double*>(matrix.ptr())});
        }
    return result;
}
struct OutputFiles
{
    std::string directory;
    int nspins = 0;
    std::optional<librpa::reader::HamiltonianCsrWriter> hamiltonian{};
    std::exception_ptr error{};
    void write_hamiltonian(const LibrpaQsgwOutput& event)
    {
        using librpa::reader::CsrFormat;
        if (event.block_index == 0)
        {
            std::ostringstream name;
            if (event.kind == LIBRPA_QSGW_HAMILTONIAN)
            {
                name << "hrs" << event.spin + 1 << "_nao_qsgw_iter_" << std::setfill('0')
                     << std::setw(4) << event.iteration << ".csr";
                hamiltonian.emplace(join_path(directory, name.str()), CsrFormat::Modern,
                                    event.dimension, event.n_blocks, event.iteration, nspins,
                                    event.spin + 1);
            }
            else
            {
                name << "qsgw_head_HR_update" << event.iteration << "_spin" << event.spin
                     << ".eV.csr";
                hamiltonian.emplace(join_path(directory, name.str()), CsrFormat::Legacy,
                                    event.dimension, event.n_blocks);
            }
        }
        hamiltonian.value().write(*event.block);
        if (hamiltonian->complete()) hamiltonian.reset();
    }
    int write(const LibrpaQsgwOutput& event)
    {
        try
        {
            std::string filename;
            std::ostringstream name;
            switch (event.kind)
            {
                case LIBRPA_QSGW_ITERATIONS:
                    filename = "qsgw_iterations.dat";
                    break;
                case LIBRPA_QSGW_EIGENVALUES:
                    filename = "qsgw_eigenvalues.dat";
                    break;
                case LIBRPA_QSGW_HARTREE:
                    filename = "qsgw_hartree.csv";
                    break;
                case LIBRPA_QSGW_MATRICES:
                    filename = "qsgw_matrices.dat";
                    break;
                case LIBRPA_QSGW_QUASIPARTICLES:
                    filename = "qsgw_qp.csv";
                    break;
                case LIBRPA_QSGW_ENERGY_QP:
                    filename = "energy_qp_" + std::to_string(event.iteration);
                    break;
                case LIBRPA_QSGW_GW_BAND:
                    name << "GW_band_spin_";
                    break;
                case LIBRPA_QSGW_KS_BAND:
                    name << "KS_band_spin_";
                    break;
                case LIBRPA_QSGW_EXX_BAND:
                    name << "EXX_band_spin_";
                    break;
                case LIBRPA_QSGW_QSGW_BAND:
                    name << "QSGW_band_spin_";
                    break;
                case LIBRPA_QSGW_HAMILTONIAN:
                case LIBRPA_QSGW_HEAD_HAMILTONIAN:
                    write_hamiltonian(event);
                    return 0;
            }
            if (filename.empty())
            {
                name << event.spin + 1 << '_' << event.iteration << ".dat";
                filename = name.str();
            }
            std::ofstream file(join_path(directory, filename),
                               event.append ? std::ios::app : std::ios::trunc);
            file.write(event.text, event.text_size);
            if (!file) throw std::runtime_error("Cannot write QSGW output " + filename);
            return 0;
        }
        catch (...)
        {
            error = std::current_exception();
            return 1;
        }
    }
};
}  // namespace

void driver::task_qsgw()
{
    using namespace librpa_int;
    using namespace global;
    if (driver_params.constants_choice == "aims" && driver_params.qsgw_vxc_basis != "state")
        throw LIBRPA_RUNTIME_ERROR("FHI-aims QSGW Vxc requires the KS-state basis");
    const auto* handler = h.get_c_handler();
    int ns, nk, nstates, naos, nspinor;
    librpa_get_meanfield_dimensions(handler, 0, &ns, &nk, &nstates, &naos, &nspinor);
    const int source_nk = nk;
    LibrpaQsgwControls controls;
    librpa_init_qsgw_controls(&controls);
    controls.min_iterations = driver_params.qsgw_min_iter;
    controls.max_iterations = driver_params.qsgw_max_iter;
    controls.unoccupied_keep = driver_params.qsgw_unoccupied_keep;
    controls.cut_mode = driver_params.qsgw_cut_mode;
    controls.mixing_beta = driver_params.qsgw_mixing_beta;
    controls.cut_shift_ha = driver_params.qsgw_cut_shift_ha;
    controls.convergence_tolerance_ev = driver_params.qsgw_convergence_tolerance_ev;
    controls.mixer = driver_params.qsgw_mixer.c_str();
    controls.velocity_mode = driver_params.qsgw_headwing_velocity.c_str();
    controls.restart_file = driver_params.qsgw_restart_file.c_str();
    controls.checkpoint_file = driver_params.qsgw_checkpoint_file.c_str();
    controls.output_matrices = driver_params.qsgw_write_iteration_matrices;
    controls.update_hartree = driver_params.qsgw_update_hartree;
    controls.output_qp = driver_params.qsgw_output_qp;
    controls.export_hamiltonian = driver_params.qsgw_export_hamiltonian_for_pyatb;
    controls.state_low = driver_params.i_state_low;
    controls.state_high = driver_params.i_state_high;
    controls.interband_velocity = driver_params.constants_choice == "aims";
    controls.expand_ibz = driver_params.crpa_enabled;
    std::vector<librpa::reader::HartreeCoulombBlock> hartree_metric;
    std::vector<librpa::reader::HartreeLriBlock> hartree_lri;
    if (controls.update_hartree)
        collective_all_stage(
            mpi_comm_global_h, "QSGW dedicated Hartree metric input",
            [&]
            {
                hartree_metric = read_hartree_coulomb_q0(
                    driver_params.input_dir, driver_params.prefix_coul_hartree,
                    driver_params.version_coul_reader, get_bool(opts.use_shrink_abfs),
                    local_atpair);
                hartree_lri = read_hartree_lri_blocks(driver_params.input_dir,
                                                      driver_params.prefix_lri_coeff_hartree,
                                                      get_bool(opts.use_shrink_abfs));
            });
    auto task = h.create_qsgw_task(opts, controls);
    librpa_prepare_qsgw_task(task.get());
    librpa_get_meanfield_dimensions(handler, 0, &ns, &nk, &nstates, &naos, &nspinor);

    const auto band_path = input_path(driver_params.input_dir, driver_params.fn_band_kpath_info);
    int has_band = 0;
    collective_root_stage(mpi_comm_global_h, "QSGW band-path discovery",
               [&]
               {
                   has_band =
                       !driver_params.fn_band_kpath_info.empty() && path_exists(band_path.c_str());
                   lib_printf("QSGW band k-path file %s %s; %s\n", band_path.c_str(),
                              has_band ? "found" : "not found",
                              has_band ? "include band-path updates" : "use SCF-grid updates only");
               });
    mpi_comm_global_h.bcast(&has_band, 1, 0);
    if (has_band)
    {
        collective_all_stage(mpi_comm_global_h, "QSGW band k-path input",
                             [&] { read_band_kpath_info(band_path); });
        mpi_comm_global_h.barrier();
        collective_all_stage(mpi_comm_global_h, "QSGW band mean-field input",
                             [&] { read_band_meanfield_data(driver_params.input_dir); });
        mpi_comm_global_h.barrier();
    }
    read_Vq_row(driver_params.input_dir, driver_params.prefix_coul_cut, opts.vq_threshold,
                local_atpair, true, driver_params.version_coul_reader,
                get_bool(opts.use_shrink_abfs));
    const bool update_head = get_bool(opts.replace_w_head) &&
                             (opts.option_dielect_func == 3 || opts.option_dielect_func == 4);
    if (update_head && driver_params.qsgw_headwing_velocity != "current_hr")
        read_headwing_input(driver_params.input_dir, false, nullptr, true);

    std::optional<librpa::reader::NativeOperatorFiles> native;
    if (driver_params.qsgw_export_hamiltonian_for_pyatb ||
        (update_head && driver_params.qsgw_headwing_velocity == "current_hr"))
    {
        std::vector<std::string> hamiltonians;
        for (int spin = 0; spin < ns; ++spin)
            hamiltonians.push_back(input_path(driver_params.input_dir,
                                              "hrs" + std::to_string(spin + 1) + "_nao.csr"));
        native.emplace(mpi_comm_global_h,
                       input_path(driver_params.input_dir, driver_params.qsgw_fn_sr),
                       input_path(driver_params.input_dir, driver_params.qsgw_fn_rr), 1.0,
                       hamiltonians, 0.5);
    }
    librpa::reader::VxcMatrices vxc, vxc_band;
    std::vector<LibrpaQsgwMatrix> vxc_views, band_views;
    std::vector<LibrpaQsgwCoulombBlock> hartree_metric_views;
    std::vector<LibrpaQsgwLriBlock> hartree_lri_views;
    LibrpaQsgwInput input{};
    collective_all_stage(
        mpi_comm_global_h, "QSGW host numerical input",
        [&]
        {
            const bool aims = driver_params.constants_choice == "aims";
            const auto& comm = mpi_comm_global_h;
            vxc = librpa::reader::read_qsgw_vxc(driver_params.input_dir,
                                                driver_params.prefix_vxc_scf, ns, source_nk,
                                                nspinor, aims, false, comm.nprocs, comm.myid);
            if (has_band)
            {
                int bs, bk, bn, ba, bc;
                librpa_get_meanfield_dimensions(handler, 1, &bs, &bk, &bn, &ba, &bc);
                vxc_band = librpa::reader::read_qsgw_vxc(
                    driver_params.input_dir, driver_params.prefix_vxc_band, bs, bk, bc, aims, true,
                    comm.nprocs, comm.myid);
            }
            vxc_views = matrix_views(vxc);
            band_views = matrix_views(vxc_band);
            input.n_vxc = vxc_views.size();
            input.vxc = vxc_views.data();
            input.n_vxc_band = band_views.size();
            input.vxc_band = band_views.data();
            input.vxc_in_ao_basis = driver_params.qsgw_vxc_basis == "nao";
            if (native) input.native_operators = &native->input();
            for (const auto& block : hartree_metric)
                hartree_metric_views.push_back({block.atom_i, block.atom_j, block.n_aux_i,
                                                block.n_aux_j, block.values.data()});
            input.n_hartree_coulomb_blocks = static_cast<int>(hartree_metric_views.size());
            input.hartree_coulomb_blocks = hartree_metric_views.data();
            for (const auto& block : hartree_lri)
                hartree_lri_views.push_back(
                    {block.atom_i,
                     block.atom_j,
                     {block.translation[0], block.translation[1], block.translation[2]},
                     block.n_aos_i,
                     block.n_aos_j,
                     block.n_aux_i,
                     block.values.data()});
            input.n_hartree_lri_blocks = static_cast<int>(hartree_lri_views.size());
            input.hartree_lri_blocks = hartree_lri_views.data();
            if (comm.is_root() && update_head && get_bool(opts.use_2d_dielectric))
            {
                const auto metadata = read_strict_2d_coulomb_head_metadata(
                    join_path(driver_params.input_dir, "librpa_2d_coulomb_head.txt"));
                input.inplane_area_bohr2 = metadata.inplane_area_bohr2;
                input.auxiliary_monopole_norm_squared = metadata.auxiliary_monopole_norm_squared;
            }
        });
    librpa_set_qsgw_input(task.get(), &input);
    // The task has its own copy.
    hartree_metric = {};
    hartree_lri = {};
    OutputFiles outputs{opts.output_dir, ns};
    librpa_set_qsgw_output_sink(
        task.get(), [](const LibrpaQsgwOutput* event, void* context)
        { return static_cast<OutputFiles*>(context)->write(*event); }, &outputs);
    std::optional<CrpaDriverInput> crpa_input;
    struct CrpaOutputFiles
    {
        CrpaDriverInput* input;
        std::string directory;
        std::exception_ptr* error;
    } crpa_outputs{nullptr, opts.output_dir, &outputs.error};
    if (driver_params.crpa_enabled)
    {
        crpa_input.emplace(read_crpa_driver_input());
        crpa_outputs.input = &*crpa_input;
        auto numerical_input = crpa_input->input();
        const auto definition = crpa_input->tracking_definition();
        LibrpaQsgwCrpaControls crpa_controls;
        librpa_init_qsgw_crpa_controls(&crpa_controls);
        crpa_controls.interval = driver_params.crpa_interval;
        crpa_controls.track_orbitals = driver_params.crpa_track_orbitals;
        crpa_controls.output_analysis = driver_params.crpa_output_analysis;
        crpa_controls.tracking_definition = definition.c_str();
        librpa_set_qsgw_crpa(
            task.get(), &numerical_input, &crpa_controls,
            [](const LibrpaCrpaResult* result, const LibrpaOrbitalResult* analysis, int state,
               int update, int final, void* context)
            {
                auto& output = *static_cast<CrpaOutputFiles*>(context);
                try
                {
                    std::ostringstream name;
                    name << "state_" << std::setfill('0') << std::setw(4) << state;
                    const auto directory =
                        join_path(join_path(output.directory, "crpa"), name.str());
                    write_crpa_state_outputs(result, *output.input, directory, state, update,
                                             final != 0, false, analysis);
                    return 0;
                }
                catch (...)
                {
                    *output.error = std::current_exception();
                    return 1;
                }
            },
            &crpa_outputs);
    }
    try
    {
        librpa_run_qsgw_task(task.get());
    }
    catch (...)
    {
        if (outputs.error) std::rethrow_exception(outputs.error);
        throw;
    }
}
