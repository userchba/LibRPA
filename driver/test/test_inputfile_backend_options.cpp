#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../driver.h"
#include "../inputfile.h"
#include "../../src/utils/dev_options.h"

namespace
{
void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

void parse(const std::string &path, const std::string &settings, bool set_cpu_default = true)
{
    driver::driver_params = driver::DriverParams{};
    librpa_init_options(&driver::opts);
    librpa_int::global::dev_opts.use_mixed_type_ddla = false;
    librpa_int::global::dev_opts.use_direct_wc = true;
    librpa_int::global::dev_opts.use_gamma_wc_range = true;
    librpa_int::global::dev_opts.release_consumed_g0w0_inputs = false;
    librpa_int::global::dev_opts.gamma_sparse_freq_stream = "auto";
    librpa_int::global::dev_opts.wc_direct_solver = "bpiv";
    {
        std::ofstream input(path);
        input << "task = print_minimax\n";
        if (set_cpu_default) input << "use_gpu_replace_scalapack = false\n";
        input << settings;
        require(bool(input), "failed to write backend input fixture");
    }
    parse_inputfile_to_params(path);
}

void check_symmetry(LibrpaSwitch exx, LibrpaSwitch gw, LibrpaSwitch rpa)
{
    require(driver::opts.use_symmetry_exx == exx && driver::opts.use_symmetry_gw == gw &&
            driver::opts.use_symmetry_rpa == rpa, "unexpected symmetry switches");
}

void check_selected(const char *linear, const char *eigen)
{
    require(std::strcmp(driver::opts.linear_algorithm, linear) == 0,
            "linear backend changed because of input whitespace/comments");
    require(std::strcmp(driver::opts.eigensolver_method, eigen) == 0,
            "eigensolver changed because of input whitespace/comments");
}

void check_libri_option(const std::string &path)
{
    const auto check = [&](const std::string &input, LibrpaParallelRouting expected,
                           const std::string &backend) {
        parse(path, input);
        require(driver::opts.parallel_routing == expected, "wrong RI contraction backend");
        const auto echo = driver::format_runtime_options(driver::opts);
        require(echo.find("parallel_routing = libri\n") != std::string::npos &&
                    echo.find("libri_option = " + backend + "\n") != std::string::npos,
                "expected separate LibRI layout and contraction backend in the log");
    };
    const auto reject = [&](const std::string &input, const std::string &reason) {
        try { parse(path, input); }
        catch (const std::runtime_error &error)
        {
            require(std::string(error.what()).find(reason) != std::string::npos,
                    "unexpected libri_option error");
            return;
        }
        throw std::runtime_error("accepted invalid libri_option input: " + input);
    };
    const std::string layout = "parallel_routing = libri  # shared layout\n";
    const std::string gdla = "libri_option = libgdla ! contractions\n";
    check(layout + "libri_option = libri\n", LIBRPA_ROUTING_LIBRI, "libri");
#ifdef LIBRPA_USE_LIBGDLA
    check("libri_option = libri\n" + gdla + layout, LIBRPA_ROUTING_LIBGDLA, "libgdla");
    check("parallel_routing = libgdla\n", LIBRPA_ROUTING_LIBGDLA, "libgdla");
#else
    reject(layout + gdla, "LIBRPA_USE_LIBGDLA");
    reject("parallel_routing = libgdla\n", "LIBRPA_USE_LIBGDLA");
#endif
    check(layout, LIBRPA_ROUTING_LIBRI, "libri");
    for (const char *value : {"", "auto", "libgdla extra", "unknown"})
        reject(layout + "libri_option = " + value + "\n", "libri_option");
    for (const std::string route : {"auto", "rtau", "atompair"})
    {
        parse(path, "parallel_routing = " + route + "\n");
        require(driver::get_routing_string(driver::opts.parallel_routing) == route,
                "unrelated parallel routing changed");
        reject("parallel_routing = " + route + "\n" + gdla, "libri_option");
    }
    reject(gdla, "libri_option");
    reject("parallel_routing = libgdla\nlibri_option = libri\n", "libri_option");
}

void check_kpara_default(const std::string &path)
{
    const auto check = [&](const std::string &input, bool expected)
    {
        try
        {
            parse(path, input);
        }
        catch (const std::runtime_error &)
        {
            // The cRPA inputs here are incomplete. The switch is set before their validation.
            require(input.find("crpa") != std::string::npos, "valid input was rejected");
        }
        require(driver::get_bool(driver::opts.use_kpara_scf_eigvec) == expected,
                ("wrong use_kpara_scf_eigvec for: " + input).c_str());
    };
    for (const std::string task : {"rpa", "exx", "exx_band", "g0w0", "g0w0_band"})
    {
        check("task = " + task + "\n", true);
        check("task = " + task + "\nuse_kpara_scf_eigvec = f\n", false);
    }
    // cRPA and the conventional response need complete wave functions.
    check("task = crpa\n", false);
    check("task = g0w0\ncrpa_enabled = t\n", false);
    check("task = qsgw\ncrpa_enabled = t\n", true);
    check("task = rpa\nchi0_method = conventional\n", false);
    check("task = rpa\ntfgrids_type = GL\n", false);
    check("task = rpa\ntfgrids_type = GL\nuse_kpara_scf_eigvec = t\n", true);
    check("task = rpa\ntfgrids_type = evenspaced_tf\n", true);
}
}

int main(int argc, char **argv)
{
    try
    {
        require(argc == 2, "backend input test requires a fixture path");
        const std::string path(argv[1]);
        check_libri_option(path);
        check_kpara_default(path);
        parse(path, "");
        require(driver::opts.use_gpu == LIBRPA_SWITCH_OFF,
                "the legacy GPU switch spelling was not accepted");
        constexpr auto on = LIBRPA_SWITCH_ON;
        constexpr auto off = LIBRPA_SWITCH_OFF;
        check_symmetry(off, off, off);
        parse(path, "use_symmetry = t # all stages\nuse_symmetry_exx = f\n");
        check_symmetry(on, on, on);
        parse(path, "use_symmetry_gw = t\nuse_symmetry_rpa = t\nuse_symmetry = f\n");
        check_symmetry(off, off, off);
        parse(path, "use_symmetry = false\nuse_symmetry = TRUE ! last value\n");
        check_symmetry(on, on, on);
        parse(path, "use_symmetry_gw = t\n");
        check_symmetry(off, on, on);
        parse(path, "use_symmetry_exx = t\nuse_symmetry_gw = t\nuse_symmetry_rpa = f\n");
        check_symmetry(on, on, off);
        parse(path, "use_gpu_replace_scalapack = true\nuse_gpu = false\n");
        require(driver::opts.use_gpu == LIBRPA_SWITCH_OFF,
                "use_gpu must take precedence over the legacy alias");
        parse(path, "use_gpu_replace_scalapack = true\nuse_gpu = Flase # corrected\n");
        require(driver::opts.use_gpu == LIBRPA_SWITCH_OFF,
                "the corrected use_gpu value must take precedence over the legacy alias");
        parse(path, "use_gpu = true extra text\n");
        require(driver::opts.use_gpu == LIBRPA_SWITCH_OFF,
                "invalid use_gpu values must use a valid legacy alias");
        parse(path, "use_gpu_replace_scalapack = flase\n");
        require(driver::opts.use_gpu == LIBRPA_SWITCH_OFF,
                "misspelled values must be corrected for the legacy alias");
        LibrpaOptions defaults;
        librpa_init_options(&defaults);
        parse(path, "use_gpu = ture\n", false);
        require(driver::opts.use_gpu == defaults.use_gpu,
                "recovering an affirmative typo must respect device availability");
        parse(path, "use_gpu =\n", false);
        require(driver::opts.use_gpu == defaults.use_gpu,
                "an empty use_gpu value must use the detected default");
#ifdef LIBRPA_USE_DDLA
        const char *ddla = "ddla";
#else
        const char *ddla = "scalapack";
#endif
#ifdef LIBRPA_USE_ELPA
        const char *elpa = "elpa";
#else
        const char *elpa = "scalapack";
#endif
        for (const std::string suffix : {"\n", "   \t\n", " # CPU backend\n", " ! CPU backend\r\n"})
        {
            parse(path, "linear_algorithm = ddla" + suffix + "eigensolver_method = ddla" + suffix);
            check_selected(ddla, ddla);
            parse(path, "linear_algorithm = scalapack" + suffix + "eigensolver_method = elpa" + suffix);
            check_selected("scalapack", elpa);
        }
        parse(path, "linear_algorithm = invalid\nlinear_algorithm = ddla # last assignment\n"
                    "eigensolver_method = invalid\neigensolver_method = ddla ! last assignment");
        check_selected(ddla, ddla);
#ifdef LIBRPA_USE_DDLA
        parse(path, "linear_algorithm = ddla # CPU backend\neigensolver_method = ddla \t\n"
                    "use_mixed_type_ddla = true\n");
        check_selected("ddla", "ddla");
        require(librpa_int::global::dev_opts.use_mixed_type_ddla,
                "valid mixed DDLA input was not preserved");
#endif
        for (const std::string name : {"linear_algorithm", "eigensolver_method", "use_symmetry"})
            for (const std::string &value : std::vector<std::string>{"unknown", "dd la", "", "DDLA", std::string(300, 'x')})
            {
                bool rejected = false;
                try { parse(path, name + " = " + value + " # invalid selection\n"); }
                catch (const std::runtime_error &error)
                {
                    rejected = std::string(error.what()).find(name) != std::string::npos;
                }
                require(rejected, "invalid backend input must be rejected explicitly");
            }
        bool rejected = false;
        try { parse(path, "linear_algorithm = elpa\n"); }
        catch (const std::runtime_error &) { rejected = true; }
        require(rejected, "ELPA is an eigensolver, not a dense linear backend");
        parse(path, "use_direct_wc = false\nuse_gamma_wc_range = false\nwc_direct_solver = lu\n"
                    "release_consumed_g0w0_inputs = true\ngamma_sparse_freq_stream = on\n");
        require(!librpa_int::global::dev_opts.use_direct_wc &&
                !librpa_int::global::dev_opts.use_gamma_wc_range &&
                librpa_int::global::dev_opts.release_consumed_g0w0_inputs &&
                librpa_int::global::dev_opts.gamma_sparse_freq_stream == "on" &&
                librpa_int::global::dev_opts.wc_direct_solver == "lu",
                "direct Wc dev options must parse");
        rejected = false;
        try { parse(path, "gamma_sparse_freq_stream = bogus\n"); }
        catch (const std::runtime_error &) { rejected = true; }
        require(rejected, "invalid gamma_sparse_freq_stream must be rejected");
#ifdef LIBRPA_USE_DDLA
        parse(path, "linear_algorithm = ddla\nwc_direct_solver = nopiv\n");
        require(librpa_int::global::dev_opts.wc_direct_solver == "nopiv",
                "nopiv solver must parse with linear_algorithm = ddla");
        rejected = false;
        try { parse(path, "linear_algorithm = scalapack\nwc_direct_solver = nopiv\n"); }
        catch (const std::runtime_error &) { rejected = true; }
        require(rejected, "nopiv solver must require linear_algorithm = ddla");
#endif
        std::cout << "BACKEND_INPUT_TEST_PASS\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
