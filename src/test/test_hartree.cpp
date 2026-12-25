#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "../api/dataset_helper.h"
#include "../api/instance_manager.h"
#include "../core/hartree.h"
#include "distributed_states.h"
#include "librpa.hpp"

using namespace librpa_int;
using librpa_test::DistributedStates;

namespace
{
constexpr double two_pi = 6.283185307179586476925286766559;
constexpr int nk = 3, nao = 3, naux = 3;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

double matrix_error(const Matz& a, const Matz& b)
{
    double error = 0.0;
    for (int i = 0; i != a.nr(); ++i)
        for (int j = 0; j != a.nc(); ++j) error = std::max(error, std::abs(a(i, j) - b(i, j)));
    return error;
}

std::map<int, Matz> distribute(const DistributedStates& states, const std::vector<Matz>& full)
{
    std::map<int, Matz> local;
    for (const int k : states.layout.grid.kpoints_local())
        local.emplace(k, states.cut(full.at(k), states.layout.aos()));
    return local;
}

std::vector<Matz> collect(const DistributedStates& states, const std::map<int, Matz>& local)
{
    require(local.size() == states.layout.grid.kpoints_local().size(),
            "Hartree matrices do not cover the local k points");
    std::vector<Matz> full;
    for (int k = 0; k != states.layout.n_kpoints(); ++k)
        full.push_back(states.share(states.layout.gather(
            states.layout.grid.owns_kpoint(k) ? local.at(k).ptr() : nullptr, states.layout.aos(),
            k)));
    return full;
}

template <typename Function>
void require_failure(const Function& function, const char* message)
{
    bool failed = false;
    try
    {
        function();
    }
    catch (const std::exception&)
    {
        failed = true;
    }
    require(failed, message);
}

struct Fixture
{
    AtomicBasis ao{std::vector<std::size_t>{2, 1}};
    AtomicBasis aux{std::vector<std::size_t>{1, 2}};
    PeriodicBoundaryData pbc;
    Cs_LRI all_cs;
    Matz metric{naux, naux, MAJOR::COL};
    std::vector<Matz> density;

    explicit Fixture(double shift)
    {
        pbc.set_latvec({1, 0, 0, 0, 1, 0, 0, 0, 1});
        std::vector<double> kvecs;
        for (int k = 0; k != nk; ++k)
        {
            kvecs.push_back(two_pi * static_cast<double>(k) / nk);
            kvecs.push_back(0.0);
            kvecs.push_back(0.0);
        }
        pbc.set_kgrids_kvec(nk, 1, 1, kvecs);
        // The general PBC setter currently accepts only an unshifted mesh.
        // Supply the shifted fractional coordinates directly to exercise the
        // core adapter's twist handling without changing that public setter.
        for (auto& k : pbc.kfrac_list) k.x += shift;
        // Nonseparable, unequal atom dimensions and raw R outside the BvK box
        // distinguish endpoint transposes, phase signs and periodic image sums.
        for (int i = 0; i != 2; ++i)
            for (int j = 0; j != 2; ++j)
                for (int r = -4; r <= 4; ++r)
                {
                    RI::Tensor<double> block(
                        {aux.get_atom_nb(i), ao.get_atom_nb(i), ao.get_atom_nb(j)});
                    for (std::size_t p = 0; p != block.shape[0]; ++p)
                        for (std::size_t a = 0; a != block.shape[1]; ++a)
                            for (std::size_t b = 0; b != block.shape[2]; ++b)
                                block(p, a, b) = 0.12 *
                                                 std::sin(0.41 + 0.73 * i + 0.31 * j + 0.57 * p +
                                                          0.23 * a + 0.87 * b + 0.46 * r) /
                                                 (1.0 + r * r);
                    all_cs.data_libri[i][{j, {r, 0, 0}}] = std::move(block);
                }
        for (int p = 0; p != naux; ++p)
            for (int q = 0; q != naux; ++q)
                metric(p, q) = (p == q ? 1.3 + 0.4 * p : 0.11 * (1 + p + q));
        const double weights[nk] = {0.2, 0.3, 0.5};
        for (int k = 0; k != nk; ++k)
        {
            Matz d(nao, nao, MAJOR::COL);
            // Trace-zero signed density differences with nonzero complex
            // offdiagonal entries at every k; no time-reversal assumption.
            for (int a = 0; a != nao; ++a)
                for (int b = 0; b != nao; ++b)
                {
                    const cplxdb u = std::polar(1.0 / std::sqrt(3.0), 0.39 * (k + 1) * (a - b));
                    const cplxdb v = std::polar(1.0 / std::sqrt(3.0), 0.71 * (k + 2) * (a - b));
                    d(a, b) = weights[k] * (u - v);
                }
            density.push_back(std::move(d));
        }
    }

    //! Upper atom pairs of the metric and the RI blocks, in turn over the ranks from first.
    HartreeInput input(const MpiCommHandler& comm, const int first = 0) const
    {
        HartreeInput result;
        int block = first;
        const auto is_local = [&] { return block++ % comm.nprocs == comm.myid; };
        for (int i = 0; i != 2; ++i)
            for (int j = i; j != 2; ++j)
            {
                if (!is_local()) continue;
                matrix v(static_cast<int>(aux[i]), static_cast<int>(aux[j]));
                for (int p = 0; p != v.nr; ++p)
                    for (int q = 0; q != v.nc; ++q)
                        v(p, q) = metric(static_cast<int>(aux.get_global_index(i, p)),
                                         static_cast<int>(aux.get_global_index(j, q)))
                                      .real();
                result.coulomb_q0.emplace(std::pair(i, j), std::move(v));
            }
        for (const auto& [i, by_jr] : all_cs.data_libri)
            for (const auto& [jr, c] : by_jr)
                if (is_local()) result.cs.data_libri[i][jr] = c;
        return result;
    }
};

// Independent finite-supercell AO oracle.  Explicitly builds an AO-pair
// product tensor, a dense four-AO ERI, contracts the real-space density, then
// Bloch-transforms the resulting operator.  No LibRI Fourier/contraction helper
// is used.  The prescribed RI C/V model is the input: this checks exact RI
// algebra and normalization, not the physical accuracy of a fitted RI basis.
std::vector<Matz> finite_supercell_reference(const Fixture& f)
{
    constexpr int n = nao * nk, m = naux * nk;
    const auto pair_index = [](int p, int a, int b) { return (p * n + a) * n + b; };
    std::vector<cplxdb> product(m * n * n, 0.0);
    const double shift = f.pbc.kfrac_list[0].x;
    for (const auto& i : f.all_cs.data_libri)
        for (const auto& jr : i.second)
        {
            const int j = jr.first.first, r = jr.first.second[0];
            const auto& c = jr.second;
            for (int cell = 0; cell != nk; ++cell)
            {
                const int other = ((cell + r) % nk + nk) % nk;
                // Finite twisted boundary condition for a shifted mesh.
                const cplxdb winding = std::polar(1.0, two_pi * shift * (r - other + cell));
                for (std::size_t p = 0; p != c.shape[0]; ++p)
                    for (std::size_t a = 0; a != c.shape[1]; ++a)
                        for (std::size_t b = 0; b != c.shape[2]; ++b)
                        {
                            const int pp = cell * naux + f.aux.get_global_index(i.first, p);
                            const int aa = cell * nao + f.ao.get_global_index(i.first, a);
                            const int bb = other * nao + f.ao.get_global_index(j, b);
                            product[pair_index(pp, aa, bb)] += winding * c(p, a, b);
                            product[pair_index(pp, bb, aa)] += std::conj(winding) * c(p, a, b);
                        }
            }
        }
    const auto eri_index = [](int a, int b, int c, int d) { return ((a * n + b) * n + c) * n + d; };
    std::vector<cplxdb> eri(n * n * n * n, 0.0);
    for (int a = 0; a != n; ++a)
        for (int b = 0; b != n; ++b)
            for (int c = 0; c != n; ++c)
                for (int d = 0; d != n; ++d)
                    for (int p = 0; p != m; ++p)
                        for (int q = 0; q != m; ++q)
                            eri[eri_index(a, b, c, d)] +=
                                product[pair_index(p, a, b)] *
                                (f.metric(p % naux, q % naux) / static_cast<double>(nk)) *
                                product[pair_index(q, c, d)];
    Matz real_density(n, n, MAJOR::ROW), h(n, n, MAJOR::ROW);
    for (int a = 0; a != n; ++a)
        for (int b = 0; b != n; ++b)
            for (int k = 0; k != nk; ++k)
                real_density(a, b) +=
                    f.density[k](a % nao, b % nao) *
                    std::polar(1.0, two_pi * f.pbc.kfrac_list[k].x * (a / nao - b / nao));
    for (int a = 0; a != n; ++a)
        for (int b = 0; b != n; ++b)
            for (int c = 0; c != n; ++c)
                for (int d = 0; d != n; ++d)
                    h(a, b) += eri[eri_index(a, b, c, d)] * real_density(d, c);
    std::vector<Matz> result;
    for (int k = 0; k != nk; ++k)
    {
        Matz hk(nao, nao, MAJOR::COL);
        for (int a = 0; a != n; ++a)
            for (int b = 0; b != n; ++b)
                hk(a % nao, b % nao) +=
                    h(a, b) *
                    std::polar(1.0 / nk, two_pi * f.pbc.kfrac_list[k].x * (b / nao - a / nao));
        result.push_back(std::move(hk));
    }
    return result;
}

// Explicit four-AO integrals between an arbitrary bra Bloch pair and each
// integration-mesh ket pair. This does not use the kernel's auxiliary charge
// or its backprojection. Physical unwrapped translations enter before forming
// the four-index integral, so folding R incorrectly changes the off-mesh oracle.
std::vector<Matz> arbitrary_k_eri_reference(const Fixture& f,
                                            const std::vector<Vector3_Order<double>>& targets)
{
    const auto pair_at = [&](const Vector3_Order<double>& k)
    {
        std::vector<cplxdb> q(naux * nao * nao, 0.0);
        for (const auto& i : f.all_cs.data_libri)
            for (const auto& jr : i.second)
            {
                const auto& c = jr.second;
                const auto& r = jr.first.second;
                const cplxdb phase =
                    std::polar(1.0, two_pi * (k.x * r[0] + k.y * r[1] + k.z * r[2]));
                for (std::size_t mu = 0; mu != c.shape[0]; ++mu)
                    for (std::size_t a = 0; a != c.shape[1]; ++a)
                        for (std::size_t b = 0; b != c.shape[2]; ++b)
                        {
                            const int p = f.aux.get_global_index(i.first, mu);
                            const int ia = f.ao.get_global_index(i.first, a);
                            const int jb = f.ao.get_global_index(jr.first.first, b);
                            q[(p * nao + ia) * nao + jb] += phase * c(mu, a, b);
                            q[(p * nao + jb) * nao + ia] += std::conj(phase) * c(mu, a, b);
                        }
            }
        return q;
    };
    std::vector<Matz> result;
    for (const auto& target : targets)
    {
        Matz h(nao, nao, MAJOR::COL);
        const auto bra = pair_at(target);
        for (int k = 0; k != nk; ++k)
        {
            const auto ket = pair_at(f.pbc.kfrac_list[k]);
            std::vector<cplxdb> eri(nao * nao * nao * nao, 0.0);
            for (int a = 0; a != nao; ++a)
                for (int b = 0; b != nao; ++b)
                    for (int c = 0; c != nao; ++c)
                        for (int d = 0; d != nao; ++d)
                            for (int p = 0; p != naux; ++p)
                                for (int q = 0; q != naux; ++q)
                                    eri[((a * nao + b) * nao + c) * nao + d] +=
                                        bra[(p * nao + a) * nao + b] * f.metric(p, q) *
                                        ket[(q * nao + c) * nao + d];
            for (int a = 0; a != nao; ++a)
                for (int b = 0; b != nao; ++b)
                    for (int c = 0; c != nao; ++c)
                        for (int d = 0; d != nao; ++d)
                            h(a, b) +=
                                eri[((a * nao + b) * nao + c) * nao + d] * f.density[k](d, c);
        }
        result.push_back(std::move(h));
    }
    return result;
}

//! Wave functions with an empty first state and a tiny occupation of the last one, which a
//! cutoff would drop. The scalar capacity 2 is already in the occupations.
MeanField occupied_states(const int nspin, const int nspinor)
{
    MeanField mf;
    mf.set(nspin, nk, 3, nao, nspinor);
    const double capacity = 2.0 / (nspin * nspinor * nk);
    for (int spin = 0; spin != nspin; ++spin)
        for (int k = 0; k != nk; ++k)
        {
            for (int band = 0; band != 3; ++band)
                mf.get_weight()[spin](k, band) = capacity * (band == 0   ? 0.0
                                                             : band == 1 ? 0.7
                                                                         : 1e-7);
            for (int spinor = 0; spinor != nspinor; ++spinor)
            {
                ComplexMatrix full(3, nao);
                for (int band = 0; band != 3; ++band)
                    for (int a = 0; a != nao; ++a)
                        full(band, a) = std::polar(
                            1.0 / std::sqrt(3.0 * nspinor),
                            0.43 * a * (band + 1) + 0.27 * k + 0.19 * spin + 0.31 * spinor * a);
                mf.get_eigenvectors()[spin][spinor][k] = std::move(full);
            }
        }
    return mf;
}

std::vector<Matz> direct_density(const MeanField& mf)
{
    std::vector<Matz> density;
    for (int k = 0; k != nk; ++k)
    {
        Matz d(nao, nao, MAJOR::COL);
        for (int spin = 0; spin != mf.get_n_spins(); ++spin)
            for (int spinor = 0; spinor != mf.get_n_spinor(); ++spinor)
            {
                const auto& c = *mf.find_wfc(spin, spinor, k);
                for (int a = 0; a != nao; ++a)
                    for (int b = 0; b != nao; ++b)
                        for (int band = 0; band != 3; ++band)
                            d(a, b) +=
                                mf.get_weight()[spin](k, band) * c(band, a) * std::conj(c(band, b));
            }
        density.push_back(std::move(d));
    }
    return density;
}

void check_density(int nspin, int nspinor)
{
    const auto mf = occupied_states(nspin, nspinor);
    const DistributedStates states(mf);
    const auto expected = direct_density(mf);
    const auto actual = collect(states, hartree_density(states.layout, states.distribute(mf)));
    for (int k = 0; k != nk; ++k)
        require(matrix_error(actual[k], expected[k]) < 2e-14,
                "Physical Hartree density spin/occupation mismatch");
}

// An even-mesh boundary needs opposite BvK images. The closed-form Hartree
// values are H(0)=1.026, H(1/2)=0.2052 and H(1/4)=their mean.
void check_even_mesh(const MpiCommHandler& comm)
{
    AtomicBasis basis{std::vector<std::size_t>{1}};
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1, 0, 0, 0, 1, 0, 0, 0, 1});
    pbc.set_kgrids_kvec(2, 1, 1, {0, 0, 0, two_pi / 2, 0, 0});
    HartreeInput input;
    if (comm.is_root())
        for (int r = 0; r != 2; ++r)
        {
            RI::Tensor<double> c({1, 1, 1});
            c(0, 0, 0) = r == 0 ? 0.3 : 0.2;
            input.cs.data_libri[0][{0, {r, 0, 0}}] = std::move(c);
        }
    // Another rank than the one with the coefficients.
    if (comm.myid == comm.nprocs - 1)
    {
        matrix v(1, 1);
        v(0, 0) = 2.7;
        input.coulomb_q0.emplace(std::pair(0, 0), std::move(v));
    }
    std::vector<Matz> density;
    for (double d : {0.3, 0.4})
    {
        Matz block(1, 1, MAJOR::COL);
        block(0, 0) = d;
        density.push_back(std::move(block));
    }
    const std::vector<Vector3_Order<double>> points{{0, 0, 0}, {0.5, 0, 0}, {0.25, 0, 0}};
    const std::map<atom_t, Vector3_Order<double>> positions{{0, {0, 0, 0}}};
    const DistributedStates mesh(2, 1, 1), path(3, 1, 1);
    check_hartree_input(input, basis, basis, comm);
    for (int convention : {0, 1})
    {
        const AtomPairBvKRemap<atom_t> remap(positions, pbc.Rlist, pbc.period, pbc.latvec,
                                             convention);
        const auto result = collect(
            path, compute_hartree_ao(basis, basis, input, pbc, mesh.layout,
                                     distribute(mesh, density), remap, {{path.layout, points}})
                      .at(0));
        for (int k = 0; k != 3; ++k)
            require(std::abs(result.at(k)(0, 0) - (k == 0   ? 1.026
                                                   : k == 1 ? 0.2052
                                                            : 0.6156)) < 2e-12,
                    "Even-mesh Hartree BvK boundary differs from closed form");
    }
}

void check_input_errors(const Fixture& f, const MpiCommHandler& comm)
{
    const auto check = [&](const HartreeInput& input)
    { check_hartree_input(input, f.ao, f.aux, comm); };
    const auto last = [&](HartreeInput input, const auto& change)
    {
        if (comm.myid == comm.nprocs - 1) change(input);
        return input;
    };
    check(f.input(comm));
    require_failure([&] { check({{}, f.input(comm).cs}); }, "A missing metric was accepted");
    require_failure([&] { check({f.input(comm).coulomb_q0, {}}); },
                    "Missing RI coefficients were accepted");
    require_failure(
        [&]
        {
            check(last(f.input(comm), [&](HartreeInput& input)
                       { input.coulomb_q0[{1, 1}] = matrix(1, 1); }));
        },
        "A metric block of a wrong size was accepted");
    require_failure(
        [&]
        {
            check(last(f.input(comm), [&](HartreeInput& input)
                       { input.coulomb_q0[{1, 0}] = matrix(2, 1); }));
        },
        "A lower atom pair was accepted");
    if (comm.nprocs == 1) return;
    require_failure(
        [&]
        {
            HartreeInput input = f.input(comm);
            if (comm.myid < 2)
            {
                input.coulomb_q0[{0, 0}] = matrix(1, 1);
                input.coulomb_q0[{0, 0}](0, 0) = f.metric(0, 0).real();
            }
            check(input);
        },
        "A metric block on two ranks was accepted");
    require_failure(
        [&]
        {
            HartreeInput input = f.input(comm);
            if (comm.myid < 2)
                input.cs.data_libri[0][{1, {2, 0, 0}}] =
                    f.all_cs.data_libri.at(0).at({1, {2, 0, 0}});
            check(input);
        },
        "An RI block on two ranks was accepted");
}

//! The input functions of the API and librpa_compute_hartree_ao.
void check_api(const bool replicated_states, const LibrpaSwitch kpara)
{
    const auto& comm = global::mpi_comm_global_h;
    Fixture fixture(0.0);
    const MeanField mf = occupied_states(1, 1);
    fixture.density = direct_density(mf);
    const auto reference = finite_supercell_reference(fixture);

    LibrpaHandler* h = librpa_create_handler(MPI_COMM_WORLD);
    const std::size_t n_ao[2]{2, 1}, n_aux[2]{1, 2};
    librpa_set_scf_dimension(h, 1, nk, 3, nao);
    librpa_set_ao_basis_wfc(h, 2, n_ao);
    librpa_set_ao_basis_aux(h, 2, n_aux);
    librpa_set_basis_convention(h, 1, 0, LIBRPA_ANGULAR_ORDER_ABS_PM, LIBRPA_RSH_COEFF_1_M,
                                LIBRPA_RSH_COEFF_1_M);
    const double lattice[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double reciprocal[9]{two_pi, 0, 0, 0, two_pi, 0, 0, 0, two_pi};
    librpa_set_latvec_and_G(h, lattice, reciprocal);
    // The API divides the occupations by the number of k points.
    std::vector<double> kvecs(3 * nk, 0.0), occupations(3 * nk), energies(3 * nk);
    for (int k = 0; k != nk; ++k) kvecs[3 * k] = two_pi * k / nk;
    for (int k = 0; k != nk; ++k)
        for (int band = 0; band != 3; ++band)
        {
            occupations[3 * k + band] = nk * mf.get_weight()[0](k, band);
            energies[3 * k + band] = band - 1.0;
        }
    librpa_set_kgrids_kvec(h, nk, 1, 1, nk, kvecs.data(), nullptr);
    librpa_set_wg_ekb_efermi(h, 1, nk, 3, occupations.data(), energies.data(), 0.5);
    for (int k = 0; k != nk; ++k)
        if (replicated_states || k % comm.nprocs == comm.myid)
            librpa_set_wfc_packed(h, 0, k, 3, nao,
                                  reinterpret_cast<const double*>(mf.find_wfc(0, 0, k)->c));
    int block = 0;
    for (const auto& [i, by_jr] : fixture.all_cs.data_libri)
        for (const auto& [jr, c] : by_jr)
        {
            if (block++ % comm.nprocs != comm.myid) continue;
            std::vector<double> values;
            for (std::size_t a = 0; a != c.shape[1]; ++a)
                for (std::size_t b = 0; b != c.shape[2]; ++b)
                    for (std::size_t mu = 0; mu != c.shape[0]; ++mu) values.push_back(c(mu, a, b));
            librpa_set_lri_coeff(h, LIBRPA_ROUTING_LIBRI, i, jr.first,
                                 static_cast<int>(c.shape[1]), static_cast<int>(c.shape[2]),
                                 static_cast<int>(c.shape[0]), jr.second.data(), values.data());
        }
    // Every rank has all pairs, and odd ranks give the off-diagonal pair as (1, 0).
    for (const auto& pair : {std::pair(0, 0), std::pair(0, 1), std::pair(1, 1)})
    {
        const bool swapped = comm.myid % 2 == 1;
        const int i = swapped ? pair.second : pair.first, j = swapped ? pair.first : pair.second;
        std::vector<double> values;
        for (std::size_t p = 0; p != n_aux[i]; ++p)
            for (std::size_t q = 0; q != n_aux[j]; ++q)
                values.push_back(fixture
                                     .metric(static_cast<int>(fixture.aux.get_global_index(i, p)),
                                             static_cast<int>(fixture.aux.get_global_index(j, q)))
                                     .real());
        const std::vector<double> zero(values.size(), 0.0);
        librpa_set_aux_bare_coulomb_k_atom_pair(h, 0, i, j, static_cast<int>(n_aux[i]),
                                                static_cast<int>(n_aux[j]), values.data(),
                                                zero.data(), 0.0);
    }

    librpa::Options options;
    options.use_kpara_scf_eigvec = kpara;
    // GPU builds use the GPU by default, but RCCL and NCCL refuse two ranks on one device.
    options.use_gpu =
        librpa_test::test_backend == "--gpu" ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    // Rank 0 asks for all k points in reverse order, another rank only for its own one.
    std::vector<int> kpoints{comm.myid % nk};
    if (comm.is_root()) kpoints = {2, 1, 0};
    if (comm.myid == 1) kpoints.clear();
    const auto ds = api::get_dataset_instance(h);
    for (int call = 0; call != 2; ++call)
    {
        const std::size_t size = kpoints.size() * nao * nao;
        std::vector<double> re(size), im(size);
        librpa_compute_hartree_ao(h, &options, static_cast<int>(kpoints.size()), kpoints.data(),
                                  nao, re.data(), im.data());
        for (std::size_t item = 0; item != kpoints.size(); ++item)
            for (int a = 0; a != nao; ++a)
                for (int b = 0; b != nao; ++b)
                {
                    const std::size_t index = (item * nao + a) * nao + b;
                    require(std::abs(cplxdb(re[index], im[index]) -
                                     reference[kpoints[item]](a, b)) < 2e-12,
                            "Hartree API result differs from the AO ERI oracle");
                }
        if (kpara == LIBRPA_SWITCH_ON) continue;
        const auto& states = ds->mf.get_eigenvectors();
        std::size_t n_states = 0;
        for (int k = 0; k != nk; ++k)
            if (const auto* c = ds->mf.find_wfc(0, 0, k))
            {
                ++n_states;
                for (int n = 0; n != c->size; ++n)
                    require(c->c[n] == mf.find_wfc(0, 0, k)->c[n],
                            "The Hartree task changed the wave functions");
            }
        std::size_t expected = 0;
        for (int k = 0; k != nk; ++k)
            expected += replicated_states || k % comm.nprocs == comm.myid;
        require(!states.empty() || expected == 0, "The Hartree task dropped the wave functions");
        require(n_states == expected, "The Hartree task moved the wave functions");
    }
    librpa_destroy_handler(h);
}

void test()
{
    const auto& comm = global::mpi_comm_global_h;
    check_even_mesh(comm);
    check_input_errors(Fixture(0.0), comm);
    double error = 0.0;
    for (double shift : {0.0, 1.0 / 6.0})
    {
        Fixture fixture(shift);
        const auto reference = finite_supercell_reference(fixture);
        std::vector<Vector3_Order<double>> targets = fixture.pbc.kfrac_list;
        targets.push_back({0.173, 0.0, 0.0});
        targets.push_back({-0.219, 0.0, 0.0});
        const DistributedStates mesh(nk, nao, 3), path(static_cast<int>(targets.size()), nao, 3);
        const auto density = distribute(mesh, fixture.density);
        // With 6 ranks and no R != 0 block on rank 0, the second start checks other owners.
        for (const int first : {0, 1})
        {
            const auto input = fixture.input(comm, first);
            const auto actual =
                collect(mesh, compute_hartree_ao(fixture.ao, fixture.aux, input, fixture.pbc,
                                                 mesh.layout, density, {},
                                                 {{mesh.layout, fixture.pbc.kfrac_list}})
                                  .at(0));
            double norm = 0.0;
            for (int k = 0; k != nk; ++k)
            {
                error = std::max(error, matrix_error(actual.at(k), reference[k]));
                for (std::size_t n = 0; n != reference[k].size(); ++n)
                    norm = std::max(norm, std::abs(reference[k].ptr()[n]));
            }
            require(norm > 1e-4, "Hartree oracle fixture is accidentally zero");
            require(error < 2e-12, "Hartree differs from finite-supercell AO ERI oracle");
        }
        const auto input = fixture.input(comm);
        const std::map<atom_t, Vector3_Order<double>> positions{{0, {0.0, 0.0, 0.0}},
                                                                {1, {0.25, 0.0, 0.0}}};
        double direct_difference = 0.0;
        const auto direct = arbitrary_k_eri_reference(fixture, targets);
        for (int convention : {0, 1})
        {
            const AtomPairBvKRemap<atom_t> remap(positions, fixture.pbc.Rlist, fixture.pbc.period,
                                                 fixture.pbc.latvec, convention);
            const auto both = compute_hartree_ao(
                fixture.ao, fixture.aux, input, fixture.pbc, mesh.layout, density, remap,
                {{mesh.layout, fixture.pbc.kfrac_list}, {path.layout, targets}});
            const auto on_mesh = collect(mesh, both.at(0)), on_path = collect(path, both.at(1));
            for (std::size_t k = 0; k != targets.size(); ++k)
            {
                // Independent three-point cardinal trigonometric interpolant
                // of the explicit four-AO mesh oracle (not kernel output).
                Matz expected(nao, nao, MAJOR::COL);
                for (int mesh_k = 0; mesh_k != nk; ++mesh_k)
                {
                    const double weight =
                        (1.0 + 2.0 * std::cos(two_pi * (targets[k].x -
                                                        fixture.pbc.kfrac_list[mesh_k].x))) /
                        nk;
                    for (int a = 0; a != nao; ++a)
                        for (int b = 0; b != nao; ++b)
                            expected(a, b) += weight * reference[mesh_k](a, b);
                }
                require(matrix_error(on_path.at(k), expected) < 2e-12,
                        "Hartree path differs from finite-mesh trigonometric oracle");
                if (k < nk)
                    require(matrix_error(on_mesh.at(k), reference[k]) < 2e-12,
                            "Hartree BvK interpolation failed mesh roundtrip");
                direct_difference =
                    std::max(direct_difference, matrix_error(on_path.at(k), direct[k]));
            }
        }
        require(direct_difference > 1e-4,
                "Hartree control does not distinguish mesh interpolation from raw-R projection");

        std::vector<Matz> zero;
        for (int k = 0; k != nk; ++k) zero.emplace_back(nao, nao, MAJOR::COL);
        const auto zero_result =
            collect(mesh, compute_hartree_ao(fixture.ao, fixture.aux, input, fixture.pbc,
                                             mesh.layout, distribute(mesh, zero), {},
                                             {{mesh.layout, fixture.pbc.kfrac_list}})
                              .at(0));
        for (int k = 0; k != nk; ++k)
            require(matrix_error(zero_result.at(k), zero[k]) < 1e-15,
                    "Zero Hartree feedback changed the reference");
    }
    for (const auto& spins : std::initializer_list<std::pair<int, int>>{{1, 1}, {2, 1}, {1, 2}})
        check_density(spins.first, spins.second);
    for (const bool replicated : {true, false})
        for (const auto kpara : {LIBRPA_SWITCH_OFF, LIBRPA_SWITCH_ON}) check_api(replicated, kpara);
    if (comm.is_root())
        std::cout << "HARTREE_RESULT ranks=" << comm.nprocs << " max_ao_eri_error=" << error
                  << '\n';
}
}  // namespace

int main(int argc, char** argv) { return librpa_test::run_mpi_test(argc, argv, test); }
