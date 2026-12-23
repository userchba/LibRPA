#pragma once
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "task_context.h"
#include "../ri.h"
#include "headwing_velocity.h"
#include "librpa_options.h"
#include "task_extension.h"
#include "vxc_projection.h"

namespace librpa_int::qsgw
{
struct TaskControls
{
    std::string qsgw_mixer = "none";
    double qsgw_mixing_beta = 0.2;
    int qsgw_min_iter = 1, qsgw_max_iter = 10;
    int qsgw_unoccupied_keep = 10, qsgw_cut_mode = 0;
    double qsgw_cut_shift_ha = 2.0 / 27.211386245988;
    bool qsgw_write_iteration_matrices = false, qsgw_output_qp = true;
    bool qsgw_export_hamiltonian_for_pyatb = true;
    // Bare 3D q0 feedback on a Gamma-containing full regular mesh, native
    // translation-only Bloch gauge (bloch_ratom=0), with unwrapped Cs.
    bool qsgw_update_hartree = true;
    std::string qsgw_headwing_velocity = "reference";
    std::string qsgw_restart_file = "none", qsgw_checkpoint_file = "qsgw_checkpoint.bin";
    double qsgw_convergence_tolerance_ev = 1.0e-4;
    int i_state_low = 0, i_state_high = 2147483647;
    bool interband_velocity = false, expand_ibz = false;
};
enum class OutputKind
{
    Iterations,
    Eigenvalues,
    Matrices,
    Quasiparticles,
    EnergyQp,
    GwBand,
    KsBand,
    ExxBand,
    QsgwBand,
    Hamiltonian,
    HeadHamiltonian,
    Hartree
};
struct TaskOutput
{
    OutputKind kind;
    int iteration = 0, spin = 0;
    bool append = false;
    std::string text;
    // One H(R) block of n_blocks, in the order of R.
    const Matz* block = nullptr;
    Vector3_Order<int> translation{0, 0, 0};
    int block_index = 0, n_blocks = 0;
};
struct TaskInput
{
    // The complete matrix of each spin and k point is on exactly one rank.
    SpinKMatrixMap vxc, vxc_band;
    VxcBasis vxc_basis = VxcBasis::State;
    std::optional<NativeOperators> native_operators;
    // Rank 0 gives the next members.
    std::optional<Matz> hartree_coulomb_q0;
    std::optional<Cs_LRI> hartree_cs_raw;
    double inplane_area_bohr2 = 0.0, auxiliary_monopole_norm_squared = 0.0;
};
class Task
{
public:
    Task(std::shared_ptr<TaskContext> dataset, const LibrpaOptions&, TaskControls);
    // Validate controls before ordinary numerical input is installed.
    void prepare();
    void set_input(TaskInput input);
    void set_output(std::function<void(const TaskOutput&)> sink);
    void set_extension(std::shared_ptr<TaskExtension> extension);
    void run();

private:
    void output_text(OutputKind, const std::string&, int iteration = 0, int spin = 0,
                     bool append = false) const;
    //! Collective. The sink gets the blocks of the listed R one at a time on rank 0.
    void output_hamiltonian(OutputKind, const AoHamiltonian&,
                            const std::vector<Vector3_Order<int>>& support, int iteration,
                            int spin) const;
    std::shared_ptr<TaskContext> dataset_;
    LibrpaOptions options_;
    TaskControls controls_;
    TaskInput input_;
    std::function<void(const TaskOutput&)> sink_;
    std::shared_ptr<TaskExtension> extension_;
    //! States of a symmetry-reduced input, before the expansion to the full mesh.
    struct IbzSource
    {
        // The same process grids as the dataset before the expansion.
        StateGrids grids;
        MeanField reference;
        // Source and complex conjugation of each full-mesh k point.
        std::vector<int> source_k;
        std::vector<bool> antiunitary;

        IbzSource(MPI_Comm comm, const MeanField& mf)
            : grids(comm, mf.get_n_kpoints(), mf.get_n_aos(), mf.get_n_bands()), reference(mf)
        {
        }
    };
    std::optional<IbzSource> ibz_;
    bool prepared_ = false, input_set_ = false, ran_ = false;
};
}  // namespace librpa_int::qsgw
