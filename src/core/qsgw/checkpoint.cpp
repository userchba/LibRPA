#include "checkpoint.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "../../mpi/collective_stage.h"
namespace librpa_int::qsgw
{
namespace
{
constexpr char CHECKPOINT_MAGIC[] = "LIBRPA_QSGW";
constexpr std::uint32_t CHECKPOINT_BYTE_ORDER = 0x01020304;
// ASCII format tags, not content hashes. Preserve the existing checkpoint bytes.
constexpr std::uint32_t REFERENCE_VELOCITY_TAG = 0x48575631;  // HWV1
constexpr std::uint32_t NATIVE_VELOCITY_TAG = 0x48575632;     // HWV2
constexpr std::uint32_t HARTREE_TAG = 0x48525431;             // HRT1

template <typename T>
void put(std::ostream& output, const T& value)
{
    output.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

void put(std::ostream& output, const cplxdb* values, const std::size_t count)
{
    output.write(reinterpret_cast<const char*>(values), count * sizeof(cplxdb));
}

// Reads on rank 0 only. The first error stops all further reads and stays
// recorded, so every rank can follow the same sequence of collective calls
// until the next agree(). Other ranks get zeros and never fail.
class Reader
{
public:
    // Input data are equal in every run. Matrices that a run derives from its input
    // have roundoff that depends on the process grid.
    static constexpr double INPUT_TOLERANCE = 1.0e-12;
    static constexpr double DERIVED_TOLERANCE = 1.0e-8;

    Reader(const std::string& filename, const MpiCommHandler& comm) : comm_(comm)
    {
        if (!comm.is_root()) return;
        input_.open(filename, std::ios::binary);
        if (!input_) fail("Cannot read QSGW checkpoint: " + filename);
    }

    bool active() const { return comm_.is_root() && error_.empty(); }
    void fail(const std::string& message)
    {
        if (active()) error_ = message;
    }
    void require(const bool condition, const std::string& message)
    {
        if (!condition) fail(message);
    }
    // Collective. Throw the recorded error on all ranks.
    void agree(const std::string& label)
    {
        collective_all_stage(comm_, "QSGW checkpoint " + label,
                             [&]
                             {
                                 if (!error_.empty()) throw std::runtime_error(error_);
                             });
    }

    void read(void* target, const std::size_t bytes)
    {
        if (!active()) return;
        input_.read(static_cast<char*>(target), static_cast<std::streamsize>(bytes));
        require(static_cast<bool>(input_), "Truncated QSGW checkpoint");
    }
    template <typename T>
    T get()
    {
        T value{};
        read(&value, sizeof(T));
        return value;
    }
    double get_real()
    {
        const double value = get<double>();
        require(std::isfinite(value), "Non-finite QSGW checkpoint value");
        return value;
    }
    void get(cplxdb* values, const std::size_t count)
    {
        read(values, count * sizeof(cplxdb));
        if (active() && !std::all_of(values, values + count,
                                     [](const cplxdb& value) {
                                         return std::isfinite(value.real()) &&
                                                std::isfinite(value.imag());
                                     }))
            fail("Non-finite QSGW checkpoint value");
    }

    void compare(const double saved, const double expected,
                 const double tolerance = INPUT_TOLERANCE)
    {
        require(std::isfinite(expected) && std::abs(saved - expected) <= tolerance,
                "QSGW checkpoint reference or update settings differ from the input");
    }
    void expect(const double expected) { compare(get_real(), expected); }
    void expect(const cplxdb* expected, const std::size_t count,
                const double tolerance = INPUT_TOLERANCE)
    {
        std::vector<cplxdb> saved(active() ? count : 0);
        get(saved.data(), saved.size());
        for (std::size_t i = 0; i < saved.size() && active(); ++i)
        {
            compare(saved[i].real(), expected[i].real(), tolerance);
            compare(saved[i].imag(), expected[i].imag(), tolerance);
        }
    }
    void expect_integer(const std::int32_t expected) { compare(get<std::int32_t>(), expected); }
    bool at_end() { return !active() || input_.peek() == std::char_traits<char>::eof(); }

private:
    const MpiCommHandler& comm_;
    std::ifstream input_;
    std::string error_;
};

// m x n where needed, and an empty matrix elsewhere.
Matz allocate_if(const bool needed, const int m, const int n, const MAJOR major)
{
    return needed ? Matz(m, n, major) : Matz(0, 0, major);
}

// The file has row-major matrices, and gather gives column-major ones.
Matz gather_rows(const StateLayout& layout, const SpinKMatrixMap& matrices, const int spin,
                 const int k)
{
    Matz matrix = layout.gather(matrices, spin, k);
    matrix.swap_to_row_major();
    return matrix;
}

void write_meanfield(std::ostream& output, const StateLayout& layout, const MeanField& meanfield)
{
    for (const int count :
         {meanfield.get_n_spins(), meanfield.get_n_kpoints(), meanfield.get_n_bands(),
          meanfield.get_n_aos(), meanfield.get_n_spinor()})
        put(output, static_cast<std::int32_t>(count));
    put(output, meanfield.get_efermi());
    for (int spin = 0; spin < meanfield.get_n_spins(); ++spin)
    {
        for (int k = 0; k < meanfield.get_n_kpoints(); ++k)
            for (int band = 0; band < meanfield.get_n_bands(); ++band)
            {
                put(output, meanfield.get_eigenvals()[spin](k, band));
                put(output, meanfield.get_weight()[spin](k, band));
            }
        for (int spinor = 0; spinor < meanfield.get_n_spinor(); ++spinor)
            for (int k = 0; k < meanfield.get_n_kpoints(); ++k)
            {
                const Matz wfc = layout.gather(meanfield, spin, spinor, k);
                put(output, wfc.ptr(), wfc.size());
            }
    }
}

// The dimensions are compared before any other data of the block is read.
void check_dimensions(Reader& input, const MeanField& reference)
{
    for (const int count :
         {reference.get_n_spins(), reference.get_n_kpoints(), reference.get_n_bands(),
          reference.get_n_aos(), reference.get_n_spinor()})
        input.require(input.get<std::int32_t>() == count,
                      "QSGW checkpoint mean-field dimensions differ from the input");
}

MeanField read_meanfield(Reader& input, const StateLayout& layout, const MeanField& reference)
{
    check_dimensions(input, reference);
    MeanField result = reference;
    result.get_efermi() = input.get_real();
    for (int spin = 0; spin < result.get_n_spins(); ++spin)
    {
        auto &energies = result.get_eigenvals()[spin], &weights = result.get_weight()[spin];
        for (int k = 0; k < result.get_n_kpoints(); ++k)
            for (int band = 0; band < result.get_n_bands(); ++band)
            {
                energies(k, band) = input.get_real();
                weights(k, band) = input.get_real();
            }
        for (auto* values : {&energies, &weights}) layout.comm().bcast(values->c, values->size, 0);
        for (int spinor = 0; spinor < result.get_n_spinor(); ++spinor)
            for (int k = 0; k < result.get_n_kpoints(); ++k)
            {
                Matz full = allocate_if(layout.comm().is_root(), layout.wfc.m(), layout.wfc.n(),
                                        MAJOR::COL);
                input.get(full.ptr(), full.size());
                auto& by_k = result.get_eigenvectors().at(spin).at(spinor);
                layout.scatter(full.ptr(), 0,
                               layout.grid.owns_kpoint(k) ? by_k.at(k).c : nullptr, layout.wfc, k);
            }
    }
    layout.comm().bcast(&result.get_efermi(), 1, 0);
    return result;
}

void check_meanfield(Reader& input, const StateLayout& layout, const MeanField& reference)
{
    check_dimensions(input, reference);
    input.expect(reference.get_efermi());
    for (int spin = 0; spin < reference.get_n_spins(); ++spin)
    {
        for (int k = 0; k < reference.get_n_kpoints(); ++k)
            for (int band = 0; band < reference.get_n_bands(); ++band)
            {
                input.expect(reference.get_eigenvals()[spin](k, band));
                input.expect(reference.get_weight()[spin](k, band));
            }
        for (int spinor = 0; spinor < reference.get_n_spinor(); ++spinor)
            for (int k = 0; k < reference.get_n_kpoints(); ++k)
            {
                const Matz wfc = layout.gather(reference, spin, spinor, k);
                input.expect(wfc.ptr(), wfc.size());
            }
    }
}

void write_matrices(std::ostream& output, const StateLayout& layout, const SpinKMatrixMap& matrices,
                    const int n_spins)
{
    for (int spin = 0; spin < n_spins; ++spin)
        for (int k = 0; k < layout.n_kpoints(); ++k)
        {
            const Matz matrix = gather_rows(layout, matrices, spin, k);
            put(output, matrix.ptr(), matrix.size());
        }
}

SpinKMatrixMap read_matrices(Reader& input, const StateLayout& layout, const int n_spins)
{
    SpinKMatrixMap result;
    const int n = layout.n_states();
    for (int spin = 0; spin < n_spins; ++spin)
    {
        result[spin];
        for (int k = 0; k < layout.n_kpoints(); ++k)
        {
            const bool local_k = layout.grid.owns_kpoint(k);
            Matz full = allocate_if(layout.comm().is_root(), n, n, MAJOR::ROW);
            input.get(full.ptr(), full.size());
            full.swap_to_col_major();
            Matz local =
                allocate_if(local_k, layout.states.m_loc(), layout.states.n_loc(), MAJOR::COL);
            layout.scatter(full.ptr(), 0, local.ptr(), layout.states, k);
            if (local_k) result[spin][k] = std::move(local);
        }
    }
    return result;
}

void check_vxc(Reader& input, const StateLayout& layout, const SpinKMatrixMap& vxc,
               const int n_spins)
{
    for (int spin = 0; spin < n_spins; ++spin)
        for (int k = 0; k < layout.n_kpoints(); ++k)
        {
            const Matz matrix = gather_rows(layout, vxc, spin, k);
            input.expect(matrix.ptr(), matrix.size(), Reader::DERIVED_TOLERANCE);
        }
}

bool live_velocity_checkpoint(const CheckpointContext& context)
{
    return context.head_mode != 0 && context.velocity_mode != "reference";
}

bool native_velocity_checkpoint(const CheckpointContext& context)
{
    return live_velocity_checkpoint(context) && context.velocity_mode == "current_hr";
}

bool hartree_checkpoint(const CheckpointContext& context)
{
    return context.hartree != nullptr;
}

// Collective. After it, the writer has nothing left to throw between two gathers.
void check_input(const CheckpointContext& context)
{
    const auto require = [](const bool condition, const char* message)
    {
        if (!condition) throw std::runtime_error(message);
    };
    collective_all_stage(
        context.layout.comm(), "QSGW checkpoint input",
        [&]
        {
            const int n_spins = context.reference.get_n_spins();
            context.layout.check(context.reference, "QSGW checkpoint reference");
            context.layout.check(context.dft_vxc, n_spins, "QSGW checkpoint Vxc");
            require((context.band_layout != nullptr) == (context.band_reference != nullptr),
                    "Incomplete QSGW band checkpoint context");
            if (context.band_reference)
            {
                context.band_layout->check(*context.band_reference, "QSGW checkpoint band");
                context.band_layout->check(context.dft_vxc_band,
                                           context.band_reference->get_n_spins(),
                                           "QSGW checkpoint band Vxc");
            }
            require(context.cut_mode == 0 || context.cut_mode == 1,
                    "QSGW checkpoint cut mode must be 0 or 1");
            require(!hartree_checkpoint(context) || (context.basis_wfc && context.basis_aux),
                    "Incomplete QSGW Hartree checkpoint context");
            if (!live_velocity_checkpoint(context)) return;
            if (native_velocity_checkpoint(context))
            {
                require(context.native_operators && context.velocity_period &&
                            context.velocity_lattice,
                        "Missing current-HR checkpoint operators or geometry");
                const auto& operators = *context.native_operators;
                require(operators.dimension ==
                                context.reference.get_n_aos() * context.reference.get_n_spinor() &&
                            static_cast<int>(operators.hamiltonian.size()) == n_spins,
                        "QSGW current-HR checkpoint requires one native DFT Hamiltonian per spin "
                        "channel");
                for (const auto& hamiltonian : operators.hamiltonian)
                    require(!hamiltonian.translations.empty(),
                            "Missing native DFT Hamiltonian in QSGW current-HR checkpoint");
                return;
            }
            require(context.velocity_mode == "rotate_reference",
                    "Unsupported QSGW checkpoint velocity convention");
            require(context.reference_velocity && !context.reference_velocity->empty() &&
                        context.reference_velocity->n_lower == context.layout.n_states(),
                    "Missing reference velocity for QSGW checkpoint");
        });
}

// Codes of the velocity convention in the file: 1 for current_hr, 2 for rotate_reference.
// HWV2 binds current-HR velocities to the method-2 native DFT baseline.
// Reference rotation retains its existing HWV1 numerical contract.
int velocity_mode_code(const CheckpointContext& context)
{
    return native_velocity_checkpoint(context) ? 1 : 2;
}
std::uint32_t velocity_tag(const CheckpointContext& context)
{
    return native_velocity_checkpoint(context) ? NATIVE_VELOCITY_TAG : REFERENCE_VELOCITY_TAG;
}

std::array<double, 9> elements(const Matrix3& matrix)
{
    return {matrix.e11, matrix.e12, matrix.e13, matrix.e21, matrix.e22,
            matrix.e23, matrix.e31, matrix.e32, matrix.e33};
}

// A block is the transposed velocity in column-major storage. The gathered
// memory is therefore v(upper, lower) in row-major order.
Matz gather_velocity_rows(const CheckpointContext& context, const int spin, const int k,
                          const int axis)
{
    const auto& velocity = *context.reference_velocity;
    return context.layout.gather(velocity.blocks[spin][k][axis].c, velocity.pairs, k);
}

// Save the immutable numerical operators, not their filenames. A resumed run
// must use the same map even if files move or keep their names but change.
void write_velocity_context(std::ostream& output, const CheckpointContext& context)
{
    put(output, velocity_tag(context));
    put(output, std::int32_t(velocity_mode_code(context)));
    if (native_velocity_checkpoint(context))
    {
        const auto& period = *context.velocity_period;
        for (int value : {period.x, period.y, period.z}) put(output, std::int32_t(value));
        for (double value : elements(*context.velocity_lattice)) put(output, value);
        const auto& operators = *context.native_operators;
        put(output, std::int32_t(operators.dimension));
        const auto write_operator = [&](const SparseOperator& input)
        {
            put(output, std::uint64_t(input.translations.size()));
            const BlockGather gather(input, operators.dimension, context.layout.comm());
            for (const auto& r : input.translations)
            {
                for (int value : {r.x, r.y, r.z}) put(output, std::int32_t(value));
                const Matz block = gather(r);
                put(output, block.ptr(), block.size());
            }
        };
        write_operator(operators.overlap);
        for (const auto& position : operators.position) write_operator(position);
        put(output, std::uint32_t(operators.hamiltonian.size()));
        for (const auto& hamiltonian : operators.hamiltonian) write_operator(hamiltonian);
        return;
    }
    for (int spin = 0; spin < context.reference.get_n_spins(); ++spin)
        for (int k = 0; k < context.layout.n_kpoints(); ++k)
            for (int axis = 0; axis < 3; ++axis)
            {
                const Matz matrix = gather_velocity_rows(context, spin, k, axis);
                put(output, matrix.ptr(), matrix.size());
            }
}

void check_velocity_context(Reader& input, const CheckpointContext& context)
{
    const bool same_tag = input.get<std::uint32_t>() == velocity_tag(context);
    const bool same_mode = input.get<std::int32_t>() == velocity_mode_code(context);
    input.require(same_tag && same_mode,
                  "QSGW checkpoint head/wing velocity convention differs from the input");
    if (native_velocity_checkpoint(context))
    {
        const auto& period = *context.velocity_period;
        for (int value : {period.x, period.y, period.z}) input.expect_integer(value);
        for (double value : elements(*context.velocity_lattice)) input.expect(value);
        const auto& operators = *context.native_operators;
        input.expect_integer(operators.dimension);
        const auto check_operator = [&](const SparseOperator& expected)
        {
            input.require(input.get<std::uint64_t>() == expected.translations.size(),
                          "QSGW checkpoint AO support differs from the input");
            const BlockGather gather(expected, operators.dimension, context.layout.comm());
            for (const auto& r : expected.translations)
            {
                for (int value : {r.x, r.y, r.z}) input.expect_integer(value);
                const Matz block = gather(r);
                input.expect(block.ptr(), block.size());
            }
        };
        check_operator(operators.overlap);
        for (const auto& position : operators.position) check_operator(position);
        input.require(input.get<std::uint32_t>() == operators.hamiltonian.size(),
                      "QSGW checkpoint native DFT spin channels differ from the input");
        for (const auto& hamiltonian : operators.hamiltonian) check_operator(hamiltonian);
        return;
    }
    for (int spin = 0; spin < context.reference.get_n_spins(); ++spin)
        for (int k = 0; k < context.layout.n_kpoints(); ++k)
            for (int axis = 0; axis < 3; ++axis)
            {
                const Matz matrix = gather_velocity_rows(context, spin, k, axis);
                input.expect(matrix.ptr(), matrix.size(), Reader::DERIVED_TOLERANCE);
            }
}

void write_context(std::ostream& output, const CheckpointContext& context)
{
    put(output, std::int32_t(context.band_reference != nullptr));
    for (const int value :
         {context.cut_mode, context.unoccupied_keep, context.nfreq, context.head_mode})
        put(output, static_cast<std::int32_t>(value));
    put(output, context.cut_shift_ha);
    put(output, context.mixing_beta);
    put(output, std::int32_t(0));  // Existing fixed-mixer code in the binary format.
    put(output, std::int32_t(0));  // Existing unweighted-residual metric code.
    for (const auto* points : {&context.kpoints, &context.band_kpoints})
    {
        put(output, static_cast<std::int32_t>(points->size()));
        for (const auto& point : *points)
            for (const double value : {point.x, point.y, point.z}) put(output, value);
    }
    put(output, static_cast<std::int32_t>(context.k_weights.size()));
    for (const double weight : context.k_weights) put(output, weight);
    const auto write_channel =
        [&](const StateLayout& layout, const MeanField& reference, const SpinKMatrixMap& vxc)
    {
        write_meanfield(output, layout, reference);
        write_matrices(output, layout, vxc, reference.get_n_spins());
    };
    write_channel(context.layout, context.reference, context.dft_vxc);
    if (context.band_reference)
        write_channel(*context.band_layout, *context.band_reference, context.dft_vxc_band);
}

void check_context(Reader& input, const CheckpointContext& context, const std::uint32_t version)
{
    input.require(input.get<std::int32_t>() == (context.band_reference != nullptr),
                  "QSGW checkpoint task differs from the input");
    for (const int value :
         {context.cut_mode, context.unoccupied_keep, context.nfreq, context.head_mode})
        input.expect_integer(value);
    input.expect(context.cut_shift_ha);
    input.expect(context.mixing_beta);
    // Fixed-mode files retain compatibility with version 1--3 checkpoints.
    // Mixer history belongs to the separate automatic-mixing implementation.
    if (version >= 2)
        input.require(input.get<std::int32_t>() == 0,
                      "Automatic-mixing checkpoints require a mixer-aware build");
    if (version >= 3)
        input.require(input.get<std::int32_t>() == 0,
                      "QSGW checkpoint requires an unsupported mixing metric");
    for (const auto* points : {&context.kpoints, &context.band_kpoints})
    {
        input.require(input.get<std::int32_t>() == static_cast<int>(points->size()),
                      "QSGW checkpoint k-point count differs from the input");
        for (const auto& point : *points)
            for (const double value : {point.x, point.y, point.z}) input.expect(value);
    }
    input.require(input.get<std::int32_t>() == static_cast<int>(context.k_weights.size()),
                  "QSGW checkpoint k-weight count differs from the input");
    for (const double weight : context.k_weights) input.expect(weight);
    const auto check_channel =
        [&](const StateLayout& layout, const MeanField& reference, const SpinKMatrixMap& vxc)
    {
        check_meanfield(input, layout, reference);
        check_vxc(input, layout, vxc, reference.get_n_spins());
    };
    check_channel(context.layout, context.reference, context.dft_vxc);
    if (context.band_reference)
        check_channel(*context.band_layout, *context.band_reference, context.dft_vxc_band);
}

// The image map is the geometric information actually used by Hartree path
// interpolation. Bind it as well as the selected convention across restarts.
std::vector<std::int32_t> hartree_images(const CheckpointContext& context)
{
    std::vector<std::int32_t> values;
    if (context.hartree_remap)
        for (const auto& [pair, translations] : context.hartree_remap->data())
            for (const auto& [r, images] : translations)
            {
                values.insert(values.end(), {static_cast<std::int32_t>(pair.first),
                    static_cast<std::int32_t>(pair.second), r.x, r.y, r.z,
                    static_cast<std::int32_t>(images.size())});
                for (const auto& image : images)
                    values.insert(values.end(), {image.x, image.y, image.z});
            }
    return values;
}

// The next two functions are collective. They call use on rank 0, in the order of the file.

// Complete rows of the q=0 metric, one atom at a time.
template <typename Use>
void for_each_metric_panel(const CheckpointContext& context, const Use& use)
{
    const auto& comm = context.layout.comm();
    const auto& basis = *context.basis_aux;
    for (int atom = 0; atom != static_cast<int>(basis.n_atoms); ++atom)
    {
        matrix panel(static_cast<int>(basis.get_atom_nb(atom)), static_cast<int>(basis.nb_total));
        for (const auto& [pair, v] : context.hartree->coulomb_q0)
        {
            if (pair.first != atom && pair.second != atom) continue;
            const bool upper = pair.first == atom;
            const int begin = static_cast<int>(
                basis.get_global_index(upper ? pair.second : pair.first, 0));
            for (int row = 0; row != panel.nr; ++row)
                for (int column = 0; column != (upper ? v.nc : v.nr); ++column)
                    panel(row, begin + column) = upper ? v(row, column) : v(column, row);
        }
        comm.reduce(MPI_IN_PLACE, panel.c, static_cast<int>(panel.size), 0, MPI_SUM);
        if (comm.is_root()) use(std::vector<cplxdb>(panel.c, panel.c + panel.size));
    }
}

// The RI blocks listed by gather_hartree_blocks, one at a time.
template <typename Use>
void for_each_ri_block(const CheckpointContext& context,
                       const std::vector<std::array<int, 6>>& blocks, const Use& use)
{
    constexpr int tag = 19321;
    const auto& comm = context.layout.comm();
    const auto& local = context.hartree->cs.data_libri;
    if (!comm.is_root())
    {
        for (const auto& [i, by_jr] : local)
            for (const auto& [jr, c] : by_jr)
                MPI_Send(c.ptr(), static_cast<int>(c.data->size()), MPI_DOUBLE, 0, tag, comm.comm);
        return;
    }
    std::vector<double> received;
    for (const auto& block : blocks)
    {
        const std::array<std::size_t, 3> shape{context.basis_aux->get_atom_nb(block[0]),
                                               context.basis_wfc->get_atom_nb(block[0]),
                                               context.basis_wfc->get_atom_nb(block[1])};
        const std::size_t size = shape[0] * shape[1] * shape[2];
        const double* values = nullptr;
        if (block[5] == comm.myid)
            values = local.at(block[0]).at({block[1], {block[2], block[3], block[4]}}).ptr();
        else
        {
            received.resize(size);
            MPI_Recv(received.data(), static_cast<int>(size), MPI_DOUBLE, block[5], tag, comm.comm,
                     MPI_STATUS_IGNORE);
            values = received.data();
        }
        use(block, shape, values);
    }
}

// HRT1: physical spin-summed weighted density, bare 3D G0=0 q0 metric in Ha,
// both unwrapped LRI endpoints, native +k.R Fourier convention, frozen DFT P0.
// Reuse the immutable reference mean field already stored in write_context.
void write_hartree_context(std::ostream& output, const CheckpointContext& context)
{
    put(output, std::int32_t(context.hartree_bvk_remap));
    const auto images = hartree_images(context);
    put(output, std::uint64_t(images.size()));
    for (const auto value : images) put(output, value);
    put(output, HARTREE_TAG);
    put(output, std::int32_t(context.basis_aux->nb_total));
    for_each_metric_panel(context, [&](const std::vector<cplxdb>& panel)
                          { put(output, panel.data(), panel.size()); });
    const auto blocks = gather_hartree_blocks(*context.hartree, context.layout.comm());
    put(output, std::uint64_t(blocks.size()));
    for_each_ri_block(context, blocks,
                      [&](const std::array<int, 6>& block, const std::array<std::size_t, 3>& shape,
                          const double* values)
                      {
                          for (int i = 0; i != 5; ++i) put(output, std::int32_t(block[i]));
                          for (const auto n : shape) put(output, std::uint64_t(n));
                          for (std::size_t i = 0; i != shape[0] * shape[1] * shape[2]; ++i)
                              put(output, values[i]);
                      });
}

void check_hartree_context(Reader& input, const CheckpointContext& context)
{
    input.require(input.get<std::int32_t>() == context.hartree_bvk_remap,
                  "QSGW checkpoint Hartree BvK convention differs");
    const auto images = hartree_images(context);
    input.require(input.get<std::uint64_t>() == images.size(),
                  "QSGW checkpoint Hartree BvK images differ");
    for (const auto value : images)
        input.require(input.get<std::int32_t>() == value,
                      "QSGW checkpoint Hartree BvK images differ");
    input.require(input.get<std::uint32_t>() == HARTREE_TAG,
                  "QSGW checkpoint Hartree kernel convention differs from the input");
    input.expect_integer(static_cast<std::int32_t>(context.basis_aux->nb_total));
    for_each_metric_panel(context, [&](const std::vector<cplxdb>& panel)
                          { input.expect(panel.data(), panel.size()); });
    const auto blocks = gather_hartree_blocks(*context.hartree, context.layout.comm());
    input.require(input.get<std::uint64_t>() == blocks.size(),
                  "QSGW checkpoint raw Hartree Cs support differs from the input");
    for_each_ri_block(context, blocks,
                      [&](const std::array<int, 6>& block, const std::array<std::size_t, 3>& shape,
                          const double* values)
                      {
                          for (int i = 0; i != 5; ++i) input.expect_integer(block[i]);
                          for (const auto n : shape)
                              input.require(
                                  input.get<std::uint64_t>() == n,
                                  "QSGW checkpoint Hartree tensor shape differs from input");
                          for (std::size_t i = 0; i != shape[0] * shape[1] * shape[2]; ++i)
                              input.expect(values[i]);
                      });
}

// Versions 8/9 retain the v3/v5 payload and identify shifted cut mode 1
// on either grid-only or band-enabled runs. Earlier mode 1 was unshifted;
// versions 6/7 identified the older grid-only mode-2 shifted cut.
// Versions 10/11 replace whole-H current-HR reconstruction with native
// DFT plus correction interpolation and bind H0(R) in the velocity context.
// Version 4 belongs to another equation/mixer branch. Do not reinterpret it.
// A +200 envelope identifies mesh-interpolated Hartree and binds its BvK convention.
std::uint32_t written_version(const CheckpointContext& context)
{
    const bool shifted_cut = context.cut_mode == 1;
    const std::uint32_t version =
        native_velocity_checkpoint(context)
            ? (shifted_cut ? 11 : 10)
            : (live_velocity_checkpoint(context) ? (shifted_cut ? 9 : 5) : (shifted_cut ? 8 : 3));
    return version + (hartree_checkpoint(context) ? 200u : 0u);
}

// Return the version without the Hartree envelope.
std::uint32_t check_version(Reader& input, const CheckpointContext& context)
{
    char magic[sizeof(CHECKPOINT_MAGIC) - 1]{};
    input.read(magic, sizeof(magic));
    input.require(std::string(magic, sizeof(magic)) == CHECKPOINT_MAGIC,
                  "Unsupported QSGW checkpoint format");
    const auto encoded_version = input.get<std::uint32_t>();
    input.require(encoded_version < 100 || encoded_version >= 200,
                  "QSGW checkpoint uses the previous direct-R Hartree path; start fresh");
    const bool hartree = encoded_version >= 200;
    const auto version = hartree ? encoded_version - 200 : encoded_version;
    const bool known = (version >= 1 && version <= 11) && version != 4;
    const bool same_order = input.get<std::uint32_t>() == CHECKPOINT_BYTE_ORDER;
    input.require(known && same_order, "Unsupported QSGW checkpoint format or byte order");
    input.require(hartree == hartree_checkpoint(context),
                  "QSGW checkpoint Hartree feedback enable differs from the input");
    input.require(version != 6 && version != 7,
                  "QSGW checkpoint versions 6/7 use the historical mode-2 cut; "
                  "automatic migration to shifted mode 1 is unsupported");
    const bool native_velocity = version == 10 || version == 11;
    const bool requested_native_velocity = native_velocity_checkpoint(context);
    input.require(native_velocity || !requested_native_velocity,
                  "QSGW current-HR native-baseline velocities require checkpoint version 10 or 11; "
                  "legacy whole-H velocity checkpoints cannot continue with this convention");
    input.require(requested_native_velocity || !native_velocity,
                  "QSGW checkpoint uses a different native-baseline head/wing velocity convention");
    const bool shifted_cut = version == 8 || version == 9 || version == 11;
    const bool requested_shifted_cut = context.cut_mode == 1;
    input.require(shifted_cut || !requested_shifted_cut,
                  "Legacy QSGW cut checkpoints cannot continue shifted mode 1; "
                  "this convention requires checkpoint version 8, 9 or 11");
    input.require(shifted_cut == requested_shifted_cut,
                  "QSGW checkpoint shifted-cut convention differs from the input");
    const bool live_velocity = version == 5 || version == 9 || native_velocity;
    input.require(live_velocity == live_velocity_checkpoint(context),
                  "QSGW checkpoint lacks the requested head/wing velocity contract");
    return version;
}
}  // namespace

void write_qsgw_checkpoint(const std::string& filename, const CheckpointContext& context,
                           const IterationSummary& summary, const MeanField& live,
                           const MeanField* band_live, const SpinKMatrixMap& hamiltonian,
                           const SpinKMatrixMap& band_hamiltonian)
{
    const auto& comm = context.layout.comm();
    const std::string temporary = filename + ".tmp";
    check_input(context);
    // The other ranks keep this stream closed, so it ignores their output.
    std::ofstream output;
    collective_all_stage(
        comm, "QSGW checkpoint state",
        [&]
        {
            context.layout.check(live, "QSGW checkpoint state");
            context.layout.check(hamiltonian, live.get_n_spins(), "QSGW checkpoint Hamiltonian");
            if (context.band_reference)
            {
                context.band_layout->check(*band_live, "QSGW checkpoint band state");
                context.band_layout->check(band_hamiltonian, band_live->get_n_spins(),
                                           "QSGW checkpoint band Hamiltonian");
            }
            if (!comm.is_root()) return;
            output.open(temporary, std::ios::binary | std::ios::trunc);
            if (!output) throw std::runtime_error("Cannot write QSGW checkpoint: " + temporary);
        });
    output.write(CHECKPOINT_MAGIC, sizeof(CHECKPOINT_MAGIC) - 1);
    put(output, written_version(context));
    put(output, CHECKPOINT_BYTE_ORDER);
    write_context(output, context);
    if (hartree_checkpoint(context)) write_hartree_context(output, context);
    if (live_velocity_checkpoint(context)) write_velocity_context(output, context);
    put(output, std::int32_t(summary.iteration));
    for (const double value :
         {summary.maximum_eigenvalue_change_ev, summary.residual_l2_ha, summary.residual_max_ha,
          summary.fermi_energy_ev, summary.gap_ev, summary.electron_count, summary.beta})
        put(output, value);
    put(output, std::int32_t(summary.converged));
    write_meanfield(output, context.layout, live);
    write_matrices(output, context.layout, hamiltonian, live.get_n_spins());
    if (context.band_reference)
    {
        write_meanfield(output, *context.band_layout, *band_live);
        write_matrices(output, *context.band_layout, band_hamiltonian, band_live->get_n_spins());
    }
    collective_all_stage(
        comm, "QSGW checkpoint output",
        [&]
        {
            if (!comm.is_root()) return;
            output.flush();
            if (!output) throw std::runtime_error("Failed to flush QSGW checkpoint: " + temporary);
            output.close();
            if (!output) throw std::runtime_error("Failed to close QSGW checkpoint: " + temporary);
            // Keep the last complete iteration if the process dies during a later write.
            std::filesystem::rename(temporary, filename);
        });
}

IterationSummary read_qsgw_checkpoint(const std::string& filename, const CheckpointContext& context,
                                      MeanField& live, MeanField* band_live,
                                      SpinKMatrixMap& hamiltonian, SpinKMatrixMap& band_hamiltonian)
{
    const auto& comm = context.layout.comm();
    check_input(context);
    Reader input(filename, comm);
    input.agree("file");
    const auto version = check_version(input, context);
    input.agree("version");
    check_context(input, context, version);
    if (hartree_checkpoint(context)) check_hartree_context(input, context);
    input.agree("input");
    if (live_velocity_checkpoint(context)) check_velocity_context(input, context);
    IterationSummary summary;
    summary.iteration = input.get<std::int32_t>();
    input.require(summary.iteration >= 1, "Invalid QSGW checkpoint iteration");
    for (double* value :
         {&summary.maximum_eigenvalue_change_ev, &summary.residual_l2_ha, &summary.residual_max_ha,
          &summary.fermi_energy_ev, &summary.gap_ev, &summary.electron_count, &summary.beta})
        *value = input.get_real();
    const int converged = input.get<std::int32_t>();
    input.require(converged == 0 || converged == 1, "Invalid QSGW checkpoint convergence flag");
    summary.converged = converged != 0;
    input.agree("velocity and summary");
    MPI_Bcast(&summary, sizeof(summary), MPI_BYTE, 0, comm.comm);
    const int n_spins = context.reference.get_n_spins();
    MeanField restored = read_meanfield(input, context.layout, context.reference);
    SpinKMatrixMap restored_h = read_matrices(input, context.layout, n_spins);
    MeanField restored_band;
    SpinKMatrixMap restored_band_h;
    if (context.band_reference)
    {
        restored_band = read_meanfield(input, *context.band_layout, *context.band_reference);
        restored_band_h = read_matrices(input, *context.band_layout, n_spins);
    }
    input.require(input.at_end(), "Unexpected trailing QSGW checkpoint data");
    input.agree("state");
    live = std::move(restored);
    hamiltonian = std::move(restored_h);
    if (context.band_reference)
    {
        *band_live = std::move(restored_band);
        band_hamiltonian = std::move(restored_band_h);
    }
    return summary;
}

}  // namespace librpa_int::qsgw
