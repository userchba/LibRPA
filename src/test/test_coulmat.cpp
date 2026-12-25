#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <map>
#include <memory>
#include <vector>

#include "../core/coulmat.h"
#include "../io/global_io.h"
#include "../mpi/base_mpi.h"
#include "../utils/constants.h"

using namespace librpa_int;

namespace
{

void add_scalar_vq_block(atpair_k_cplx_mat_t& vq, const atom_t atom_i, const atom_t atom_j,
                         const Vector3_Order<double>& q, const std::complex<double> value)
{
    auto block = std::make_shared<ComplexMatrix>(1, 1);
    (*block)(0, 0) = value;
    vq[atom_i][atom_j][q] = std::move(block);
}

void add_scalar_vq_blocks(atpair_k_cplx_mat_t& vq, const Vector3_Order<double>& q,
                          const std::map<atom_t, std::map<atom_t, std::complex<double>>>& blocks)
{
    for (const auto& [atom_i, row] : blocks)
    {
        for (const auto& [atom_j, value] : row)
        {
            add_scalar_vq_block(vq, atom_i, atom_j, q, value);
        }
    }
}

void scale_replicated_collective_input(atpair_k_cplx_mat_t& vq)
{
    const double scale = 1.0 / static_cast<double>(global::mpi_comm_global_h.nprocs);
    for (auto& [atom_i, row] : vq)
    {
        (void)atom_i;
        for (auto& [atom_j, q_blocks] : row)
        {
            (void)atom_j;
            for (auto& [q, block] : q_blocks)
            {
                (void)q;
                *block *= scale;
            }
        }
    }
}

PeriodicBoundaryData make_full_pbc()
{
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    const std::vector<double> kvecs{0.0, 0.0, 0.0, TWO_PI / 3.0, 0.0, 0.0, TWO_PI * 2.0 / 3.0,
                                    0.0, 0.0};
    pbc.set_kgrids_kvec(3, 1, 1, kvecs);
    return pbc;
}

PeriodicBoundaryData make_reduced_pbc()
{
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    const std::vector<double> kvecs_ibz{0.0, 0.0, 0.0, TWO_PI / 3.0, 0.0, 0.0};
    const std::vector<std::vector<Vector3_Order<double>>> full_kstars{
        {{0.0, 0.0, 0.0}}, {{1.0 / 3.0, 0.0, 0.0}, {-1.0 / 3.0, 0.0, 0.0}}};
    pbc.set_irreducible_kgrids_kvec(3, 1, 1, kvecs_ibz, full_kstars);
    return pbc;
}

SymmetryContext make_two_atom_inversion_context(const PeriodicBoundaryData& pbc)
{
    SymmetryContext ctx;
    const Matrix3 lattice(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    ctx.set_crystal_structure(lattice, lattice, {{0, 0}, {1, 0}},
                              {{0, {0.25, 0.0, 0.0}}, {1, {0.75, 0.0, 0.0}}});

    SymmetryOperation identity;
    identity.rotation.Identity();
    identity.translation = {0.0, 0.0, 0.0};

    SymmetryOperation inversion;
    inversion.rotation = Matrix3(-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    inversion.translation = {0.0, 0.0, 0.0};

    ctx.set_rspace_operations({identity, inversion});
    ctx.set_available();
    ctx.build_periodic_mappings(pbc, pbc.Rlist);
    ctx.build_rsh_rotations(
        {-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M, LIBRPA_RSH_COEFF_1_M}, 0);
    ctx.build_kstar_member_rotations(0);
    return ctx;
}

SymmetryContext make_single_atom_antiunitary_context(const PeriodicBoundaryData& pbc)
{
    SymmetryContext ctx;
    const Matrix3 lattice(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    ctx.set_crystal_structure(lattice, lattice, {{0, 0}}, {{0, {0.0, 0.0, 0.0}}});

    SymmetryOperation identity;
    identity.rotation.Identity();
    identity.translation = {0.0, 0.0, 0.0};
    ctx.set_rspace_operations({identity});

    SymmetrySpinOperation spin_unitary;
    SymmetrySpinOperation spin_antiunitary;
    spin_antiunitary.antiunitary = true;
    ctx.set_symmetry_spin_operations({spin_unitary, spin_antiunitary}, false);

    ctx.set_available();
    ctx.build_periodic_mappings(pbc, pbc.Rlist);
    ctx.build_rsh_rotations(
        {-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M, LIBRPA_RSH_COEFF_1_M}, 0);
    ctx.build_kstar_member_rotations(0);
    return ctx;
}

// Sum a distributed V(R) over ranks. Each block of the q-star route must have one owner.
atpair_R_mat_t collect_unique_vr(const atpair_R_mat_t& local, const AtomicBasis& basis,
                                 const PeriodicBoundaryData& pbc, const bool ordered)
{
    const auto& comm = global::mpi_comm_global_h;
    atpair_R_mat_t result;
    int n_pairs = 0, n_local = 0;
    for (atom_t i = 0; i != static_cast<atom_t>(basis.n_atoms); ++i)
        for (atom_t j = ordered ? 0 : i; j != static_cast<atom_t>(basis.n_atoms); ++j)
        {
            ++n_pairs;
            const bool owned = local.count(i) && local.at(i).count(j);
            n_local += owned;
            for (const auto& R : pbc.Rlist)
            {
                int owners = owned && local.at(i).at(j).count(R);
                auto block = std::make_shared<matrix>(basis[i], basis[j]);
                if (owners) *block = *local.at(i).at(j).at(R);
                MPI_Allreduce(MPI_IN_PLACE, &owners, 1, MPI_INT, MPI_SUM, comm.comm);
                assert(owners == 1);
                MPI_Allreduce(MPI_IN_PLACE, block->c, block->size, MPI_DOUBLE, MPI_SUM, comm.comm);
                result[i][j][R] = block;
            }
        }
    // No rank keeps the complete matrix if another rank can take a pair.
    if (comm.nprocs > 1 && basis.n_atoms > 1) assert(n_local < n_pairs);
    return result;
}

void assert_full_vr_matches_full(const atpair_R_mat_t& actual, const atpair_R_mat_t& expected,
                                 const double tolerance = 1e-12)
{
    assert(!actual.empty());
    assert(actual.size() == expected.size());
    for (const auto& [atom_i, row] : actual)
    {
        assert(expected.count(atom_i) != 0);
        assert(row.size() == expected.at(atom_i).size());
        for (const auto& [atom_j, R_blocks] : row)
        {
            assert(expected.at(atom_i).count(atom_j) != 0);
            assert(R_blocks.size() == expected.at(atom_i).at(atom_j).size());
            for (const auto& [R, block] : R_blocks)
            {
                assert(expected.at(atom_i).at(atom_j).count(R) != 0);
                const auto& reference = expected.at(atom_i).at(atom_j).at(R);
                assert(block != nullptr && reference != nullptr);
                assert(block->nr == reference->nr && block->nc == reference->nc);
                for (std::size_t index = 0; index != block->size; ++index)
                {
                    const double difference = std::abs(block->c[index] - reference->c[index]);
                    if (difference >= tolerance)
                    {
                        std::cerr << "V(R) mismatch for atom_pair=(" << atom_i << "," << atom_j
                                  << ") R=(" << R.x << "," << R.y << "," << R.z
                                  << ") index=" << index << " actual=" << block->c[index]
                                  << " expected=" << reference->c[index]
                                  << " difference=" << difference << std::endl;
                    }
                    assert(difference < tolerance);
                }
            }
        }
    }
}

void test_vq_to_full_vr_inversion_matches_full_bz()
{
    const auto pbc_full = make_full_pbc();
    const auto pbc_symmetry = make_reduced_pbc();
    auto symmetry_context = make_two_atom_inversion_context(pbc_symmetry);

    AtomicBasis basis_abf(std::vector<std::size_t>{1, 1});
    basis_abf.set_l_shells({{0}, {0}});

    const std::map<atom_t, std::map<atom_t, std::complex<double>>> gamma_blocks{
        {0, {{0, {1.5, 0.0}}, {1, {0.4, 0.0}}}}, {1, {{1, {1.5, 0.0}}}}};
    const std::map<atom_t, std::map<atom_t, std::complex<double>>> representative_blocks{
        {0, {{0, {2.1, 0.0}}, {1, {-0.7, 0.5}}}}, {1, {{1, {1.4, 0.0}}}}};
    const std::map<atom_t, std::map<atom_t, std::complex<double>>> inversion_blocks{
        {0, {{0, {1.4, 0.0}}, {1, {-0.7, -0.5}}}}, {1, {{1, {2.1, 0.0}}}}};

    atpair_k_cplx_mat_t vq_symmetry;
    add_scalar_vq_blocks(vq_symmetry, pbc_symmetry.klist.at(0), gamma_blocks);
    add_scalar_vq_blocks(vq_symmetry, pbc_symmetry.klist.at(1), representative_blocks);
    scale_replicated_collective_input(vq_symmetry);

    atpair_k_cplx_mat_t vq_full;
    add_scalar_vq_blocks(vq_full, pbc_full.klist.at(0), gamma_blocks);
    add_scalar_vq_blocks(vq_full, pbc_full.klist.at(1), representative_blocks);
    add_scalar_vq_blocks(vq_full, pbc_full.klist.at(2), inversion_blocks);

    SymmetryContext no_symmetry;
    const auto expected = FT_Vq(global::mpi_comm_global_h, basis_abf, no_symmetry, vq_full,
                                pbc_full, false, false);
    const auto actual = FT_Vq(global::mpi_comm_global_h, basis_abf, symmetry_context, vq_symmetry,
                              pbc_symmetry, false, true);

    assert_full_vr_matches_full(collect_unique_vr(actual, basis_abf, pbc_symmetry, false),
                                expected);
}

void test_vq_to_full_vr_antiunitary_matches_full_bz()
{
    const auto pbc_full = make_full_pbc();
    const auto pbc_symmetry = make_reduced_pbc();
    auto symmetry_context = make_single_atom_antiunitary_context(pbc_symmetry);

    AtomicBasis basis_abf(std::vector<std::size_t>{1});
    basis_abf.set_l_shells({{0}});

    atpair_k_cplx_mat_t vq_symmetry;
    add_scalar_vq_block(vq_symmetry, 0, 0, pbc_symmetry.klist.at(0), {1.5, 0.0});
    add_scalar_vq_block(vq_symmetry, 0, 0, pbc_symmetry.klist.at(1), {2.1, -0.7});
    scale_replicated_collective_input(vq_symmetry);

    atpair_k_cplx_mat_t vq_full;
    add_scalar_vq_block(vq_full, 0, 0, pbc_full.klist.at(0), {1.5, 0.0});
    add_scalar_vq_block(vq_full, 0, 0, pbc_full.klist.at(1), {2.1, -0.7});
    add_scalar_vq_block(vq_full, 0, 0, pbc_full.klist.at(2), {2.1, 0.7});

    SymmetryContext no_symmetry;
    const auto expected =
        FT_Vq(global::mpi_comm_global_h, basis_abf, no_symmetry, vq_full, pbc_full, false, false);
    const auto actual = FT_Vq(global::mpi_comm_global_h, basis_abf, symmetry_context, vq_symmetry,
                              pbc_symmetry, false, true);

    assert_full_vr_matches_full(collect_unique_vr(actual, basis_abf, pbc_symmetry, false),
                                expected);
}

void test_qstar_to_real_reordered_and_translated_cells()
{
    // 49 elements cross the 32-element FFT tile. Complex off-diagonal
    // entries exercise antiunitary restoration before the transform.
    auto pbc = make_reduced_pbc();
    auto ctx = make_single_atom_antiunitary_context(pbc);
    constexpr int n = 7;
    AtomicBasis basis(std::vector<std::size_t>{n});
    basis.set_l_shells({std::vector<int>(n, 0)});
    auto q = std::make_shared<ComplexMatrix>(n, n);
    auto g = std::make_shared<ComplexMatrix>(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
        {
            (*g)(i, j) = 1.0 + i + j;
            (*q)(i, j) = {0.5 + i + j, 0.25 * (i - j)};
        }
    atpair_k_cplx_mat_t vq;
    vq[0][0][pbc.klist[0]] = std::make_shared<ComplexMatrix>(*g);
    vq[0][0][pbc.klist[1]] = std::make_shared<ComplexMatrix>(*q);
    scale_replicated_collective_input(vq);

    auto check = [&]()
    {
        const auto result = collect_unique_vr(
            FT_Vq(global::mpi_comm_global_h, basis, ctx, vq, pbc, true, true), basis, pbc, true);
        for (const auto& r : pbc.Rlist)
        {
            const auto phase = std::polar(1.0, -TWO_PI * r.x / 3.0);
            const auto& actual = *result.at(0).at(0).at(r);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                {
                    const auto expected = ((*g)(i, j).real() + 2 * ((*q)(i, j) * phase).real()) / 3.0;
                    assert(std::abs(actual(i, j) - expected) < 1.e-12);
                }
        }
    };
    std::reverse(pbc.Rlist.begin(), pbc.Rlist.end());
    check();
    // Outside the FFT index range, but physically periodic.
    pbc.Rlist.front().x += 3 * pbc.period.x;
    check();
    pbc.Rlist.pop_back();
    check();
}

void test_distributed_qstar_with_unequal_atoms()
{
    // The inversion exchanges atoms 0 <-> 1 and 2 <-> 3, so a target pair needs source
    // blocks of other owners. The two species have different block sizes.
    const auto pbc_full = make_full_pbc();
    const auto pbc = make_reduced_pbc();
    SymmetryContext ctx;
    ctx.set_crystal_structure(pbc.latvec, pbc.G, {{0, 0}, {1, 0}, {2, 1}, {3, 1}},
                              {{0, {0.25, 0, 0}}, {1, {0.75, 0, 0}},
                               {2, {0.1, 0, 0}}, {3, {0.9, 0, 0}}});
    SymmetryOperation identity, inversion;
    identity.rotation.Identity();
    identity.translation = {0, 0, 0};
    inversion.rotation = Matrix3(-1, 0, 0, 0, 1, 0, 0, 0, 1);
    inversion.translation = {0, 0, 0};
    ctx.set_rspace_operations({identity, inversion});
    ctx.set_available();
    ctx.build_periodic_mappings(pbc, pbc.Rlist);
    ctx.build_rsh_rotations(
        {-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M, LIBRPA_RSH_COEFF_1_M}, 0);
    ctx.build_kstar_member_rotations(0);
    AtomicBasis basis(std::vector<std::size_t>{2, 2, 5, 5});
    basis.set_l_shells({{0, 0}, {0, 0}, std::vector<int>(5, 0), std::vector<int>(5, 0)});

    const int partner[4] = {1, 0, 3, 2};
    const auto raw = [](int i, int j, int a, int b, bool gamma)
    {
        return std::complex<double>(1.0 / (1 + i + 2 * j + a + 3 * b),
                                    gamma ? 0.0 : 0.1 * (i + 1) + 0.03 * a - 0.07 * b * (j + 1));
    };
    // Hermitian V(q), and also inversion symmetric at Gamma.
    const auto value = [&](int i, int j, int a, int b, bool gamma)
    {
        auto z = raw(i, j, a, b, gamma) + std::conj(raw(j, i, b, a, gamma));
        if (gamma)
            z += raw(partner[i], partner[j], a, b, true) + raw(partner[j], partner[i], b, a, true);
        return z;
    };
    const auto& comm = global::mpi_comm_global_h;
    atpair_k_cplx_mat_t vq, vq_full;
    int ipair = 0;
    for (int i = 0; i != 4; ++i)
        for (int j = i; j != 4; ++j, ++ipair)
            for (int iq = 0; iq != 3; ++iq)
            {
                // q = 2/3 is the inversion image of the representative q = 1/3.
                const int si = iq == 2 ? partner[i] : i, sj = iq == 2 ? partner[j] : j;
                auto block = std::make_shared<ComplexMatrix>(basis[i], basis[j]);
                for (int a = 0; a != block->nr; ++a)
                    for (int b = 0; b != block->nc; ++b)
                        (*block)(a, b) = value(si, sj, a, b, iq == 0);
                vq_full[i][j][pbc_full.klist.at(iq)] = block;
                if (iq < 2 && ipair % comm.nprocs == comm.myid) vq[i][j][pbc.klist.at(iq)] = block;
            }
    for (const bool ordered : {false, true})
    {
        const auto expected = FT_Vq(comm, basis, {}, vq_full, pbc_full, ordered, false);
        const auto actual = FT_Vq(comm, basis, ctx, vq, pbc, ordered, true);
        assert_full_vr_matches_full(collect_unique_vr(actual, basis, pbc, ordered), expected);
    }
}

void test_ordered_vq_with_time_reversal()
{
    // A non-square block crosses a transform tile. The Gamma block is
    // screened out. R = -2 is its own inverse on this even grid.
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1, 0, 0, 0, 1, 0, 0, 0, 1});
    pbc.set_period(4, 1, 1);
    std::reverse(pbc.Rlist.begin(), pbc.Rlist.end());
    const Vector3_Order<double> q{0.25, 0, 0}, edge{0.5, 0, 0};
    pbc.map_irk_ks = {{{0, 0, 0}, {{0, 0, 0}}}, {q, {-q, q}}, {edge, {edge}}};
    AtomicBasis basis(std::vector<std::size_t>{5, 7});
    atpair_k_cplx_mat_t vq;
    auto v = std::make_shared<ComplexMatrix>(5, 7);
    auto w = std::make_shared<ComplexMatrix>(5, 7);
    for (int k = 0; k < 35; ++k)
    {
        v->c[k] = {0.2 * k, 1.0 - 0.3 * k};
        w->c[k] = {2.0 + k, 0.0};
    }
    vq[0][1][q] = v;
    vq[0][1][edge] = w;
    auto transform = [&](bool ordered) {
        return FT_Vq(global::mpi_comm_global_h, basis, {}, vq, pbc, ordered, false);
    };
    assert(!transform(false).count(1));
    const auto vr = transform(true);
    for (const auto &r : pbc.Rlist)
    {
        const auto phase = std::polar(1., -TWO_PI * 0.25 * r.x);
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < 7; ++j)
            {
                const double e = (*w)(i, j).real() * std::cos(TWO_PI * 0.5 * r.x);
                const auto z = (*v)(i, j);
                const auto &ij = *vr.at(0).at(1).at(r);
                const auto &ji = *vr.at(1).at(0).at(r);
                assert(std::abs(ij(i, j) - (2 * (z * phase).real() + e) / 4) < 1.e-12);
                assert(std::abs(ji(j, i) - (2 * (std::conj(z) * phase).real() + e) / 4) < 1.e-12);
            }
    }
    // An explicit reverse pair takes precedence over reconstruction.
    vq[1][0][edge] = std::make_shared<ComplexMatrix>(7, 5);
    const auto explicit_vr = transform(true);
    for (const auto &r : pbc.Rlist)
        assert(std::abs((*explicit_vr.at(1).at(0).at(r))(1, 0)) < 1.e-12);
}

}  // namespace

int main(int argc, char* argv[])
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    global::init_global_mpi(MPI_COMM_WORLD);
    global::init_global_io(false, "stdout", false);

    test_qstar_to_real_reordered_and_translated_cells();
    test_ordered_vq_with_time_reversal();
    test_vq_to_full_vr_inversion_matches_full_bz();
    test_distributed_qstar_with_unequal_atoms();
    test_vq_to_full_vr_antiunitary_matches_full_bz();

    global::finalize_global_io();
    global::finalize_global_mpi();
    MPI_Finalize();
    return 0;
}
