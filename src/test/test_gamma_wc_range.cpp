// Wc(i omega) at Gamma in the range of a rank-deficient auxiliary transformation U:
// U^T Wc U must not change. The wings of the model lie outside the range of U.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

#include "../core/gamma_wc_range.h"
#include "../core/direct_2d_bridge.h"
#include "../utils/constants.h"
#include "../utils/dev_options.h"
#include "distributed_states.h"

using namespace librpa_int;

namespace
{
constexpr int n_small = 140, n_large = 180, true_rank = 100;

void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

Matz random_matrix(int m, int n, unsigned seed)
{
    std::mt19937 generator(seed);
    std::uniform_real_distribution<double> values(-1.0, 1.0);
    Matz result(m, n, MAJOR::COL);
    for (int j = 0; j != n; ++j)
        for (int i = 0; i != m; ++i) result(i, j) = values(generator);
    return result;
}

Matz collect(const Matz &local, const ArrayDesc &desc)
{
    Matz result(desc.m(), desc.n(), MAJOR::COL);
    for (int i = 0; i != desc.m_loc(); ++i)
        for (int j = 0; j != desc.n_loc(); ++j)
            result(desc.indx_l2g_r(i), desc.indx_l2g_c(j)) = local(i, j);
    MPI_Allreduce(MPI_IN_PLACE, result.ptr(), result.size(), MPI_CXX_DOUBLE_COMPLEX, MPI_SUM,
                  desc.comm());
    return result;
}

Matz complex_copy(const Matd &real)
{
    Matz result(real.nr(), real.nc(), MAJOR::COL);
    for (int i = 0; i != real.nr(); ++i)
        for (int j = 0; j != real.nc(); ++j) result(i, j) = real(i, j);
    return result;
}

double max_difference(const Matz &a, const Matz &b)
{
    double error = 0.0;
    for (std::size_t k = 0; k != a.size(); ++k)
        error = std::max(error, std::abs(a.ptr()[k] - b.ptr()[k]));
    return error;
}

void test()
{
    // Both sizes need this block size on every grid, otherwise the basis is not reduced.
    setenv("LIBRPA_ABF_BLOCK", "32", 1);
    BlacsCtxtHandler grid(MPI_COMM_WORLD);
    grid.init();
    grid.set_square_grid();
    librpa_test::init_test_backend(grid);
    const Vector3_Order<double> q(0, 0, 0);

    PeriodicBoundaryData pbc;
    pbc.set_latvec({4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 12.0});
    pbc.set_kgrids_kvec(1, 1, 1, {0.0, 0.0, 0.0});
    pbc.set_kq_mapping({0});
    const AtomicBasis basis_wfc(std::vector<std::size_t>{1, 1});
    const AtomicBasis basis_abf(std::vector<std::size_t>{85, n_small - 85});
    MeanField mf(1, 1, 2, 2);
    velocity_matrix_t velocity;
    initialize_velocity_matrix(velocity, 1, 1, 2);
    mf.get_eigenvals()[0](0, 0) = -0.5;
    mf.get_eigenvals()[0](0, 1) = 0.5;
    mf.get_weight()[0](0, 0) = 2.0;
    auto &wfc = mf.get_eigenvectors()[0][0][0];
    wfc.create(2, 2);
    wfc.zero_out();
    wfc(0, 0) = wfc(1, 1) = 1.0;
    for (int alpha = 0; alpha != 2; ++alpha)
        velocity[0][0][alpha](0, 1) = velocity[0][0][alpha](1, 0) = 0.2 + 0.1 * alpha;
    TFGrids grids(6);
    grids.generate_minimax(1.0, 8.0);
    const auto frequencies = grids.get_freq_nodes();

    // V has one large eigenvalue, as at Gamma.
    auto factor = random_matrix(n_small, n_small, 1);
    factor *= 1.0 / std::sqrt(n_small);
    auto coulomb = factor * factor.get_transpose();
    for (int i = 0; i != n_small; ++i)
    {
        coulomb(i, i) += 0.5;
        for (int j = 0; j != n_small; ++j) coulomb(i, j) += 3.0;
    }
    Cs_LRI coefficients;
    coefficients.use_libri = true;
    atpair_k_cplx_mat_t blocks;
    if (grid.myid == 0)  // every block has one owner
    {
        const auto values = random_matrix(n_small, 2, 2);
        for (int I = 0; I != 2; ++I)
        {
            const int first = basis_abf.get_part_range()[I], count = basis_abf[I];
            for (int J = 0; J != 2; ++J)
            {
                RI::Tensor<double> tensor({std::size_t(count), 1UL, 1UL});
                for (int i = 0; i != count; ++i)
                    tensor(i, 0, 0) = 0.2 * values(first + i, J).real();
                coefficients.data_libri[I][{J, {0, 0, 0}}] = tensor;
                if (I > J) continue;
                auto block = std::make_shared<ComplexMatrix>(count, basis_abf[J]);
                for (int i = 0; i != count; ++i)
                    for (int j = 0; j != as_int(basis_abf[J]); ++j)
                        (*block)(i, j) = coulomb(first + i, basis_abf.get_part_range()[J] + j);
                blocks[I][J][q] = block;
            }
        }
    }

    diele_func headwing(mf, velocity, pbc.kfrac_list, basis_wfc, basis_abf, frequencies, 2, 2, 1,
                        n_small, pbc, global::mpi_comm_global_h, grid);
    headwing.configure_strict_2d_coulomb_head(true, TWO_PI);
    headwing.init(0.0, blocks);
    headwing.cal_head();
    headwing.cal_wing(coefficients, 0.0, blocks);
    require(headwing.get_wing_auxiliary()[0].absmax() > 1e-3, "the model has no wings");
    const auto head = headwing.get_head_vec();
    const std::vector<double> epsmac(head.begin(), head.end());

    const auto transformation = [&](int rank) {
        const auto full = random_matrix(n_small, rank, 3) * random_matrix(rank, n_large, 4);
        AbfTransform result(grid, n_small, n_large);
        result.tiles.emplace(q, get_local_mat(full, result.desc));
        return result;
    };

    KPointBlacsParallelContext kctx(KPointBlacsProcessShape(1, grid.nprocs, true),
                                    MPI_COMM_WORLD, 1);
    ArrayDesc desc_wfc(kctx.blacs_h);
    desc_wfc.init(2, 2, 1, 1, 0, 0);
    SymmetryContext symmetry;
    Chi0 response(mf, basis_wfc, basis_abf, pbc, symmetry, grids, kctx, desc_wfc, false, false);
    // chi0 of the space of transform. Every frequency has another matrix.
    const auto store_response = [&](const AbfTransform &transform, const ArrayDesc &desc) {
        const auto u = collect(transform.tiles.at(q), transform.desc);
        std::map<double, std::map<Vector3_Order<double>, Matd>> tiles;
        for (std::size_t f = 0; f != frequencies.size(); ++f)
        {
            const auto x = u * random_matrix(n_large, 9, 5 + f);
            double norm = 0.0;
            for (std::size_t k = 0; k != x.size(); ++k) norm += std::norm(x.ptr()[k]);
            const auto chi = get_local_mat(x * x.get_transpose(), desc);
            Matd tile(chi.nr(), chi.nc(), MAJOR::COL);
            for (std::size_t k = 0; k != tile.size(); ++k)
                tile.ptr()[k] = -3.0 / norm * chi.ptr()[k].real();
            tiles[frequencies[f]].emplace(q, std::move(tile));
        }
        direct_2d::store_blacs_chi0(&response, desc, {}, std::move(tiles));
    };

    const auto full = transformation(true_rank);
    auto range = make_gamma_wc_range(full, q, blocks, basis_abf, headwing, grid);
    require(range != nullptr, "the rank-deficient transformation was not reduced");
    require(range->desc.m() == true_rank && range->u.desc.m() == true_rank, "wrong rank");

    ArrayDesc desc(grid);
    desc.init(n_small, n_small, full.desc.mb(), full.desc.mb(), 0, 0);
    const auto u_full = collect(full.tiles.at(q), full.desc);
    const auto u_range = collect(range->u.tiles.at(q), range->u.desc);
    require(max_difference(u_full.get_transpose() * u_full,
                           u_range.get_transpose() * u_range) < 1e-10,
            "the reduced transformation has another product");

#ifdef LIBRPA_USE_DDLA
    const bool gpu = grid.ddla_handle != nullptr;
    const bool use_ddla = gpu || grid.ddla_cpu_handle != nullptr;
#else
    const bool gpu = false;
    const bool use_ddla = false;
#endif
    global::dev_opts.use_direct_wc = true;
    const auto compare = [&](const char *solver, bool strict_2d) {
        global::dev_opts.wc_direct_solver = solver;
        headwing.use_2d_dielectric = strict_2d;
        store_response(full, desc);
        const auto reference = compute_Wc_freq_q(
            response, blocks, blocks, 0.0, true, 3, epsmac, &headwing, grid, desc, false, ".", gpu,
            "scalapack", use_ddla ? "ddla" : "scalapack");
        store_response(range->u, range->desc);
        const auto v_perp = range->v_perp, wings = range->wings;  // the solver releases them
        const auto reduced = compute_Wc_gamma_range(response, q, *range, headwing, strict_2d);
        range->v_perp = v_perp;
        range->wings = wings;
        require(reduced.real_q.size() == frequencies.size(), "frequencies are missing");
        double error = 0.0;
        for (const double frequency : frequencies)
        {
            const auto wc = reference.real_q.empty()
                ? reference.complex_q.at(frequency).at(q)
                : complex_copy(reference.real_q.at(frequency).at(q));
            const auto expected = u_full.get_transpose() * collect(wc, desc) * u_full;
            const auto actual = u_range.get_transpose() *
                collect(complex_copy(reduced.real_q.at(frequency).at(q)), range->desc) * u_range;
            error = std::max(error, max_difference(actual, expected) / expected.absmax());
        }
        return error;
    };
    double error = 0.0;
    for (const bool strict_2d : {true, false})
    {
        error = std::max({error, compare("lu", strict_2d), compare("bpiv", strict_2d)});
        if (use_ddla) error = std::max(error, compare("nopiv", strict_2d));
    }
    // The part of the wings outside the range must matter in this model.
    for (auto &product : range->wing_wing) product.fill(0.0);
    const double without_outside = compare("lu", true);
    if (grid.myid == 0)
        std::cout << "GAMMA_WC_RANGE ranks=" << grid.nprocs << " relative error=" << error
                  << " without w^T V w=" << without_outside << std::endl;
    require(error < 1e-10, "Wc in the range of the transformation differs");
    require(without_outside > 1e-6, "the model does not test the wings");

    range = make_gamma_wc_range(transformation(n_small), q, blocks, basis_abf, headwing, grid);
    require(range == nullptr, "a transformation of full rank must be kept");
}
}  // namespace

int main(int argc, char **argv) { return librpa_test::run_mpi_test(argc, argv, test); }
