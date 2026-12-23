#include "correlation_potential.h"

#include <cmath>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

#include "../../mpi/collective_stage.h"
#include "../analycont.h"

namespace librpa_int
{
namespace qsgw
{
namespace
{

bool finite_complex(const cplxdb value)
{
    return std::isfinite(value.real()) && std::isfinite(value.imag());
}

void validate_parameter_count(const int count,
                              const std::size_t data_size,
                              const char* label)
{
    if (count < -1 || count == 0 || (count == 1 && data_size > 1))
    {
        throw std::invalid_argument(
            std::string(label) +
            " must be -1 or at least 2 for a multi-point continuation");
    }
}

void validate_settings(
    const StateLayout& layout,
    const MeanField& meanfield,
    const std::vector<double>& source_frequencies,
    const CorrelationPotentialSettings& settings)
{
    if (!meanfield.initialized() ||
        meanfield.get_n_kpoints() != layout.n_kpoints() ||
        meanfield.get_n_bands() != layout.n_states())
    {
        throw std::invalid_argument(
            "QSGW correlation potential mean field differs from its state layout");
    }
    if (!std::isfinite(meanfield.get_efermi()))
    {
        throw std::invalid_argument(
            "QSGW correlation potential Fermi energy is non-finite");
    }
    for (const auto& eigenvalues : meanfield.get_eigenvals())
        for (std::size_t i = 0; i < eigenvalues.size; ++i)
            if (!std::isfinite(eigenvalues.c[i]))
                throw std::invalid_argument(
                    "QSGW correlation potential eigenvalue is non-finite");

    if (source_frequencies.size() < 2)
    {
        throw std::invalid_argument(
            "QSGW correlation potential requires matching multi-point frequency data");
    }
    double previous = -1.0;
    for (const double frequency : source_frequencies)
    {
        if (!std::isfinite(frequency) || frequency <= 0.0 ||
            frequency <= previous)
        {
            throw std::invalid_argument(
                "QSGW imaginary frequencies must be finite, positive, and strictly increasing");
        }
        previous = frequency;
    }

    validate_parameter_count(settings.n_params_anacon,
                             settings.resample_imagfreqs.empty()
                                 ? source_frequencies.size()
                                 : settings.resample_imagfreqs.size(),
                             "n_params_anacon");
    if (!settings.resample_imagfreqs.empty())
    {
        validate_parameter_count(settings.n_params_anacon_resample,
                                 source_frequencies.size(),
                                 "n_params_anacon_resample");
        double previous_imaginary = -1.0;
        for (const cplxdb frequency : settings.resample_imagfreqs)
        {
            if (!finite_complex(frequency) || frequency.real() != 0.0 ||
                frequency.imag() <= 0.0 ||
                frequency.imag() <= previous_imaginary)
            {
                throw std::invalid_argument(
                    "QSGW resampling points must be strictly increasing positive imaginary frequencies");
            }
            previous_imaginary = frequency.imag();
        }
    }

    if (settings.mode != CorrelationPotentialMode::ModeA &&
        settings.mode != CorrelationPotentialMode::ModeB)
    {
        throw std::invalid_argument(
            "QSGW correlation potential mode is invalid");
    }
}

void validate_sigma(const StateLayout& layout,
                    const std::vector<double>& source_frequencies,
                    const std::map<double, Matz>& sigma)
{
    if (sigma.size() != source_frequencies.size())
        throw std::invalid_argument(
            "QSGW correlation potential requires matching multi-point frequency data");
    for (const double frequency : source_frequencies)
    {
        const auto sigma_it = sigma.find(frequency);
        if (sigma_it == sigma.end())
            throw std::invalid_argument(
                "QSGW self-energy map is missing a requested frequency");
        const Matz& matrix = sigma_it->second;
        if (matrix.nr() != layout.states.m_loc() || matrix.nc() != layout.states.n_loc())
            throw std::invalid_argument("QSGW self-energy matrix has an invalid shape");
        for (std::size_t i = 0; i < matrix.size(); ++i)
            if (!finite_complex(matrix.ptr()[i]))
                throw std::invalid_argument("QSGW self-energy matrix contains non-finite data");
    }
}

std::unique_ptr<AnalyCont> fit_element(const std::vector<cplxdb>& source_points,
                                       const std::vector<const Matz*>& source_matrices,
                                       const int row, const int column,
                                       const CorrelationPotentialSettings& settings)
{
    std::vector<cplxdb> source_data;
    source_data.reserve(source_matrices.size());
    for (const Matz* matrix : source_matrices)
    {
        source_data.push_back((*matrix)(row, column));
    }

    if (settings.resample_imagfreqs.empty())
    {
        return make_analycont(settings.anacon_method, settings.n_params_anacon, source_points,
                              source_data, settings.anacon_ridge_lambda,
                              settings.anacon_ridge_den_weight, settings.anacon_aaa_tolerance);
    }

    const auto source_pade =
        make_analycont(settings.anacon_method, settings.n_params_anacon_resample, source_points,
                       source_data, settings.anacon_ridge_lambda, settings.anacon_ridge_den_weight,
                       settings.anacon_aaa_tolerance);
    std::vector<cplxdb> resampled_data;
    resampled_data.reserve(settings.resample_imagfreqs.size());
    for (const cplxdb frequency : settings.resample_imagfreqs)
    {
        const cplxdb value = source_pade->get(frequency);
        if (!finite_complex(value))
        {
            throw std::runtime_error(
                "QSGW first-stage analytic continuation produced non-finite data");
        }
        resampled_data.push_back(value);
    }
    return make_analycont(settings.anacon_method, settings.n_params_anacon,
                          settings.resample_imagfreqs, resampled_data, settings.anacon_ridge_lambda,
                          settings.anacon_ridge_den_weight, settings.anacon_aaa_tolerance);
}

cplxdb evaluate_element(const AnalyCont& pade, const double target_energy)
{
    const cplxdb result = pade.get(cplxdb(target_energy, 0.0));
    if (!finite_complex(result))
    {
        throw std::runtime_error("QSGW analytic continuation produced non-finite data");
    }
    return result;
}

// Fitted elements F_ij(E) at E = E_i and at E = E_j. Mode B evaluates off-diagonal
// elements at the Fermi level, so both are equal there and on the diagonal.
struct FittedElements
{
    Matz at_row_energy, at_column_energy;
};

FittedElements fit_local_elements(const StateLayout& layout, const MeanField& meanfield,
                                  const int spin, const int kpoint,
                                  const std::vector<double>& source_frequencies,
                                  const std::map<double, Matz>& sigma,
                                  const CorrelationPotentialSettings& settings)
{
    validate_sigma(layout, source_frequencies, sigma);
    std::vector<cplxdb> source_points;
    std::vector<const Matz*> source_matrices;
    source_points.reserve(source_frequencies.size());
    source_matrices.reserve(source_frequencies.size());
    for (const double frequency : source_frequencies)
    {
        source_points.emplace_back(0.0, frequency);
        source_matrices.push_back(&sigma.at(frequency));
    }
    const ArrayDesc& states = layout.states;
    const auto energy = [&](const int band)
    { return meanfield.get_eigenvals()[spin](kpoint, band) - meanfield.get_efermi(); };
    const bool mode_a = settings.mode == CorrelationPotentialMode::ModeA;
    const int rows = states.m_loc(), columns = states.n_loc();
    FittedElements result{Matz(rows, columns, MAJOR::COL), {}};
    result.at_column_energy = mode_a ? Matz(rows, columns, MAJOR::COL) : result.at_row_energy;

    std::exception_ptr error;
#pragma omp parallel for schedule(dynamic)
    for (int column = 0; column < columns; ++column)
    {
        try
        {
            const int j = states.indx_l2g_c(column);
            for (int row = 0; row < rows; ++row)
            {
                // Sigma(i omega) need not be Hermitian: fit both ordered elements.
                const int i = states.indx_l2g_r(row);
                const auto fit = fit_element(source_points, source_matrices, row, column, settings);
                const bool at_fermi_level = !mode_a && i != j;
                result.at_row_energy(row, column) =
                    evaluate_element(*fit, at_fermi_level ? 0.0 : energy(i));
                if (mode_a)
                    result.at_column_energy(row, column) = evaluate_element(*fit, energy(j));
            }
        }
        catch (...)
        {
#pragma omp critical(librpa_qsgw_correlation_error)
            if (!error) error = std::current_exception();
        }
    }
    if (error) std::rethrow_exception(error);
    return result;
}

}  // namespace

SpinKMatrixMap build_qsgw_correlation_potential(
    const StateLayout& layout,
    const MeanField& meanfield,
    const std::vector<double>& source_frequencies,
    const SpinKFrequencyMatrixMap& sigma_imaginary_axis,
    const CorrelationPotentialSettings& settings)
{
    validate_settings(layout, meanfield, source_frequencies, settings);
    std::map<int, std::map<int, FittedElements>> fitted;
    collective_all_stage(
        layout.comm(), "QSGW correlation potential",
        [&]
        {
            for (int spin = 0; spin < meanfield.get_n_spins(); ++spin)
                for (const int kpoint : layout.grid.kpoints_local())
                {
                    const auto by_k = sigma_imaginary_axis.find(spin);
                    if (by_k == sigma_imaginary_axis.end() || by_k->second.count(kpoint) == 0)
                        throw std::invalid_argument("QSGW self-energy map is incomplete");
                    fitted[spin][kpoint] =
                        fit_local_elements(layout, meanfield, spin, kpoint, source_frequencies,
                                           by_k->second.at(kpoint), settings);
                }
        });

    SpinKMatrixMap result;
    for (int spin = 0; spin < meanfield.get_n_spins(); ++spin)
    {
        result[spin];
        for (const int kpoint : layout.grid.kpoints_local())
        {
            // V_ij = [F_ij(E_i) + F_ji(E_i)^* + F_ij(E_j) + F_ji(E_j)^*] / 4.
            const auto& [row_energy, column_energy] = fitted[spin][kpoint];
            const Matz row_adjoint = layout.adjoint(row_energy);
            const bool shared = settings.mode == CorrelationPotentialMode::ModeB;
            const Matz column_adjoint = shared ? row_adjoint : layout.adjoint(column_energy);
            Matz potential(row_energy.nr(), row_energy.nc(), MAJOR::COL);
            for (std::size_t i = 0; i < potential.size(); ++i)
                potential.ptr()[i] =
                    0.5 * (0.5 * (row_energy.ptr()[i] + column_adjoint.ptr()[i]) +
                           0.5 * (column_energy.ptr()[i] + row_adjoint.ptr()[i]));
            result[spin][kpoint] = std::move(potential);
        }
    }
    return result;
}

}  // namespace qsgw
}  // namespace librpa_int
