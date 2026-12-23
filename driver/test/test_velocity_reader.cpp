#include "../driver.h"
#include "../read_data.h"

#include "../../src/io/global_io.h"
#include "../../src/mpi/global_mpi.h"
#include "../../src/utils/constants.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <string>
#include <vector>

using namespace librpa_int;
using cplx = std::complex<double>;

namespace
{
constexpr int n_spins = 2, n_bands = 7;

// Hermitian velocity in the units of the file.
cplx element(const int spin, const int ik, const int axis, const int i, const int j)
{
    if (i > j) return std::conj(element(spin, ik, axis, j, i));
    return {std::sin(1.0 + spin + 2 * ik + 7 * axis + 31 * i + 57 * j),
            i == j ? 0.0 : std::cos(2.0 + 3 * spin + 5 * ik + 11 * axis + 13 * i + 17 * j)};
}

void write_text(const std::string &path, const std::vector<int> &order)
{
    std::ofstream out(path);
    out << order.size() << '\n' << n_spins << '\n' << n_bands << "\n1\n" << std::setprecision(17);
    for (int spin = 0; spin != n_spins; ++spin)
        for (const int ik : order)
            for (int axis = 0; axis != 3; ++axis)
            {
                out << axis + 1 << ' ' << ik + 1 << ' ' << spin + 1 << '\n';
                for (int i = 0; i != n_bands; ++i)
                {
                    for (int j = 0; j != n_bands; ++j)
                    {
                        const auto value = element(spin, ik, axis, i, j);
                        out << ' ' << value.real() << ' ' << value.imag();
                    }
                    out << '\n';
                }
            }
}

void write_binary_v1(const std::string &path, const std::vector<int> &kpoints)
{
    std::ofstream out(path, std::ios::binary);
    const auto write = [&](const auto &value)
    { out.write(reinterpret_cast<const char *>(&value), sizeof(value)); };
    const int nk = static_cast<int>(kpoints.size());
    for (const std::int32_t value : {-12345680, 29, nk, n_spins, n_bands, 1, 3}) write(value);
    const std::int64_t table = 7 * 4 + nk * 12;
    const std::int64_t block = n_spins * 3 * n_bands * n_bands * 16;
    for (int i = 0; i != nk; ++i)
    {
        write(std::int32_t{kpoints[i] + 1});
        write(std::int64_t{table + i * block});
    }
    for (const int ik : kpoints)
        for (int spin = 0; spin != n_spins; ++spin)
            for (int axis = 0; axis != 3; ++axis)
                for (int i = 0; i != n_bands; ++i)
                    for (int j = 0; j != n_bands; ++j) write(element(spin, ik, axis, i, j));
}

void write_aims(const std::string &path, const int ik)
{
    std::ofstream out(path, std::ios::binary);
    const auto write = [&](const auto &value)
    { out.write(reinterpret_cast<const char *>(&value), sizeof(value)); };
    const int n_pairs = n_bands * (n_bands + 1) / 2;
    for (const std::int32_t value : {ik + 1, 1, n_bands, n_pairs, n_spins, 3}) write(value);
    for (int axis = 0; axis != 3; ++axis)
        for (int spin = 0; spin != n_spins; ++spin)
            for (int im = 0; im != n_bands; ++im)
                for (int in = im; in != n_bands; ++in) write(element(spin, ik, axis, in, im));
}

// Every element with lower < n_lower is on one rank and equals the reference.
void check(const DistributedVelocity &velocity, const int n_lower, const std::vector<int> &source_ik,
           const double scale)
{
    assert(velocity.n_lower == n_lower);
    const int nk = static_cast<int>(source_ik.size());
    std::vector<int> owners(n_spins * nk * 3 * n_bands * n_bands, 0);
    double error = 0.0;
    for (int spin = 0; spin != n_spins; ++spin)
        for (const int ik : velocity.kpoints)
            for (int axis = 0; axis != 3; ++axis)
            {
                const auto &block = velocity.blocks[spin][ik][axis];
                for (int row = 0; row != block.nr; ++row)
                    for (int column = 0; column != block.nc; ++column)
                    {
                        const int upper = velocity.pairs.indx_l2g_c(row);
                        const int lower = velocity.pairs.indx_l2g_r(column);
                        ++owners[(((spin * nk + ik) * 3 + axis) * n_bands + upper) * n_bands +
                                 lower];
                        error = std::max(
                            error, std::abs(block(row, column) - scale * element(spin, source_ik[ik],
                                                                                 axis, upper, lower)));
                    }
            }
    MPI_Allreduce(MPI_IN_PLACE, owners.data(), static_cast<int>(owners.size()), MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);
    for (std::size_t i = 0; i != owners.size(); ++i)
        assert(owners[i] == (static_cast<int>(i % n_bands) < n_lower ? 1 : 0));
    assert(error < 1e-14);
}

void check_failure(const std::function<void()> &read)
{
    bool failed = false;
    try
    {
        read();
    }
    catch (const std::exception &)
    {
        failed = true;
    }
    assert(failed);
}

void test_formats(const std::string &dir, const BlacsCtxtHandler &grid)
{
    const std::vector<int> all{0, 1, 2, 3};
    const bool root = grid.myid == 0;
    if (root)
    {
        write_text(dir + "text.txt", all);
        write_text(dir + "shuffled", {2, 0, 3, 1});
        write_binary_v1(dir + "binary", all);
        // The k points of one velocity in two files.
        write_binary_v1(dir + "split", {3, 1});
        write_binary_v1(dir + "split_1.dat", {0, 2});
        write_binary_v1(dir + "incomplete", {0, 1, 3});
        std::filesystem::copy_file(dir + "binary", dir + "truncated");
        std::filesystem::resize_file(dir + "truncated",
                                     std::filesystem::file_size(dir + "binary") - 8);
        for (const int ik : all) write_aims(dir + "mommat_00000" + std::to_string(ik + 1) + ".dat", ik);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    const double unit = ANG2BOHR / HA2EV;
    const int n_groups = std::min(2, grid.nprocs);
    const KPointBlacsParallelContext groups(
        KPointBlacsProcessShape(n_groups, grid.nprocs / n_groups, true), MPI_COMM_WORLD, 4);
    const KPointBlacsParallelContext groups_selected(
        KPointBlacsProcessShape(n_groups, grid.nprocs / n_groups, true), MPI_COMM_WORLD, 2);

    // Bands 0 and 1 are occupied for one spin, band 2 also for the other.
    MeanField mf(n_spins, 4, n_bands, 1), mf_selected(n_spins, 2, n_bands, 1);
    for (int ik = 0; ik != 4; ++ik)
        for (int band = 0; band != 3; ++band)
            for (int spin = band / 2; spin != n_spins; ++spin)
            {
                mf.get_weight()[spin](ik, band) = 0.25;
                if (ik < 2) mf_selected.get_weight()[spin](ik, band) = 0.5;
            }

    for (const bool by_kpoint : {false, true})
        for (const bool all_pairs : {false, true})
        {
            const int n_lower = all_pairs ? n_bands : 3;
            const auto make = [&]
            {
                return make_headwing_velocity(mf, grid, by_kpoint ? &groups : nullptr, all_pairs);
            };
            for (const std::string name : {"text.txt", "shuffled", "binary", "split"})
            {
                auto velocity = make();
                read_velocity(dir + name, velocity);
                check(velocity, n_lower, all, unit);
            }
            auto velocity = make();
            read_velocity_aims(dir, "mommat_", velocity);
            check(velocity, n_lower, all, 1.0);
            check(redistribute_velocity(velocity, grid, by_kpoint ? nullptr : &groups), n_lower,
                  all, 1.0);

            // Points 3 and 1 of the file, in this order.
            const std::vector<int> source_to_target{-1, 1, -1, 0};
            for (const std::string name : {"text.txt", "shuffled", "binary", "split", "incomplete"})
            {
                auto selected = make_headwing_velocity(
                    mf_selected, grid, by_kpoint ? &groups_selected : nullptr, all_pairs);
                read_velocity(dir + name, selected, source_to_target);
                check(selected, n_lower, {3, 1}, unit);
            }
            check_failure([&] { read_velocity(dir + "incomplete", velocity); });
            check_failure([&] { read_velocity(dir + "truncated", velocity); });
            check_failure([&] { read_velocity(dir + "text.txt", velocity, {0, 1, 2}); });
        }
}
}  // namespace

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    global::init_global_mpi(MPI_COMM_WORLD);
    global::init_global_io();
    {
        const auto &comm = global::mpi_comm_global_h;
        const auto test_dir = std::filesystem::temp_directory_path() /
                              ("librpa_test_velocity_reader_" + std::to_string(comm.nprocs));
        if (comm.is_root())
        {
            std::filesystem::remove_all(test_dir);
            std::filesystem::create_directories(test_dir / "formats");

            std::ofstream out(test_dir / "velocity_matrix.txt");
            out << "1\n1\n1\n1\n";
            out << "1 1 1\n2.0 3.0\n";
            out << "2 1 1\n4.0 5.0\n";
            out << "3 1 1\n6.0 7.0\n";
            out.close();

            // A second prefix match must not shadow the canonical ABACUS text file.
            std::ofstream(test_dir / "velocity_matrix_h.txt") << "not a LibRPA velocity file\n";
            std::ofstream(test_dir / "vxc.txt") << "1\n1\n1\n-0.5 -13.6057\n";
        }
        comm.barrier();

        BlacsCtxtHandler grid(MPI_COMM_WORLD);
        grid.init();
        grid.set_square_grid();

        MeanField mf(1, 1, 1, 1);
        auto velocity = make_headwing_velocity(mf, grid, nullptr);
        read_velocity_abacus(test_dir.string(), "velocity_matrix", velocity);
        const auto gathered = gather_velocity(velocity, 0, 0, 1, comm);
        if (comm.is_root())
            assert(std::abs(gathered(0, 0) - 4.0 * ANG2BOHR / HA2EV) < 1e-12);

        test_formats((test_dir / "formats").string() + "/", grid);

        driver::DriverParams params;
        params.input_preset = "abacus";
        params.apply_input_preset();
        std::vector<matrix> vxc;
        assert(read_vxc((test_dir / params.fn_vxc_scf).string(), vxc) == 0);
        assert(vxc.size() == 1 && std::abs(vxc[0](0, 0) + 0.5) < 1e-12);

        comm.barrier();
        if (comm.is_root()) std::filesystem::remove_all(test_dir);
    }
    global::finalize_global_io();
    global::finalize_global_mpi();
    MPI_Finalize();
}
