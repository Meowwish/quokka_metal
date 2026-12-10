// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testSSPResponse.cpp
/// \brief Independent tests of the SSP response tables (particles/ssp_response.hpp) without the simulation: the synthetic
///        piecewise-linear table against a hard-coded oracle, and the importer of the external death-time response
///        (format /1) on the synthetic fixture scripts/old_ssp/tests/fixtures/external_response (label
///        synthetic_validation_only).
///
/// Every model input is a validation input.
///
/// Modes (problem.mode): "synthetic" (synthetic table) and "external" (importer contract; needs old_agb.external.file,
/// old_agb.external.file_fnv1a64 and old_agb.external.acknowledge_qualification).

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "AMReX.H"
#include "AMReX_BLassert.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_ParmParse.H"
#include "AMReX_Print.H"

#include "particles/ssp_response.hpp"

namespace
{
namespace ssp = quokka::ssp_response;
constexpr const char *kTag = "SSPResponse test";

int g_failures = 0; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
void check(bool condition, std::string const &what)
{
	if (!condition) {
		++g_failures;
	}
	if (!condition && !amrex::ParallelDescriptor::IOProcessor()) {
		amrex::AllPrint() << "[" << kTag << "] FAIL: (rank " << amrex::ParallelDescriptor::MyProc() << ") " << what << "\n";
		return;
	}
	amrex::Print() << "[" << kTag << "] " << (condition ? "pass: " : "FAIL: ") << what << "\n";
}

//-------------------- synthetic table --------------------
constexpr double kGyr = 3.15576e16; // s
//-------------------- Independent oracle of the synthetic response --------------------
// Components: 0 mass, 1 C12, 2 N14, 3 O16. Values at the age nodes 1, 2, 4, 8 Gyr and slopes per Gyr per segment.
struct OracleCurve {
	std::array<long double, 4> value;
	std::array<long double, 3> slope_per_Gyr;
};
// [component][Z node]
const std::array<std::array<OracleCurve, 2>, 4> kOracle = {{
    {{{.value = {0.25L, 0.30L, 0.33L, 0.34L}, .slope_per_Gyr = {0.05L, 0.015L, 0.0025L}},
      {.value = {0.27L, 0.32L, 0.36L, 0.38L}, .slope_per_Gyr = {0.05L, 0.02L, 0.005L}}}},
    {{{.value = {0.001L, 0.002L, 0.003L, 0.0032L}, .slope_per_Gyr = {0.001L, 0.0005L, 0.00005L}},
      {.value = {0.0012L, 0.0024L, 0.0036L, 0.004L}, .slope_per_Gyr = {0.0012L, 0.0006L, 0.0001L}}}},
    {{{.value = {0.0L, 0.0L, 0.0L, 0.0L}, .slope_per_Gyr = {0.0L, 0.0L, 0.0L}}, {.value = {0.0L, 0.0L, 0.0L, 0.0L}, .slope_per_Gyr = {0.0L, 0.0L, 0.0L}}}},
    {{{.value = {0.002L, 0.0025L, 0.004L, 0.0045L}, .slope_per_Gyr = {0.0005L, 0.00075L, 0.000125L}},
      {.value = {0.0022L, 0.003L, 0.0048L, 0.0055L}, .slope_per_Gyr = {0.0008L, 0.0009L, 0.000175L}}}},
}};
constexpr std::array<long double, 4> kNodesGyr = {1.0L, 2.0L, 4.0L, 8.0L};

auto oracle(int comp, double age_s, double Z) -> long double
{
	const long double a = static_cast<long double>(age_s) / static_cast<long double>(kGyr);
	int seg = 2;
	if (a < 2.0L) {
		seg = 0;
	} else if (a < 4.0L) {
		seg = 1;
	}
	const long double wz = (static_cast<long double>(Z) - 0.01L) / 0.01L;
	long double out = 0.0L;
	for (int iz = 0; iz < 2; ++iz) {
		const auto &c = kOracle[comp][iz];
		const long double f = c.value[seg] + (c.slope_per_Gyr[seg] * (a - kNodesGyr[seg]));
		out += ((iz == 0) ? (1.0L - wz) : wz) * f;
	}
	return out;
}

// Stable oracle increment over (a0, a1]: integral of the hard-coded per-segment slopes, evaluated in seconds.
// Interval pieces hi - lo are differences of doubles within a factor 2 (exact by Sterbenz' lemma); each slope is a
// literal value divided by the Gyr constant. Note: on this platform (Apple arm64) long double is IEEE double, so the
// oracle relies on this exact-difference formulation rather than on extended precision.
auto oracleIncrement(int comp, double a0_s, double a1_s, double Z) -> long double
{
	const long double wz = (static_cast<long double>(Z) - 0.01L) / 0.01L;
	long double out = 0.0L;
	for (int iz = 0; iz < 2; ++iz) {
		long double sum = 0.0L;
		for (int seg = 0; seg < 3; ++seg) {
			const double node_lo = static_cast<double>(kNodesGyr[seg]) * kGyr;
			const double node_hi = static_cast<double>(kNodesGyr[seg + 1]) * kGyr;
			const double lo = std::max(a0_s, node_lo);
			const double hi = std::min(a1_s, node_hi);
			if (hi > lo) {
				sum += (kOracle[comp][iz].slope_per_Gyr[seg] / static_cast<long double>(kGyr)) * static_cast<long double>(hi - lo);
			}
		}
		out += ((iz == 0) ? (1.0L - wz) : wz) * sum;
	}
	return out;
}
auto syntheticTable() -> ssp::Table
{
	ssp::Table t;
	t.model_id = ssp::synthetic_model_name;
	t.covers = "unit test";
	t.ages = {1.0 * kGyr, 2.0 * kGyr, 4.0 * kGyr, 8.0 * kGyr};
	t.metallicities = {0.01, 0.02};
	t.isotopes = {"C12", "N14", "O16"};
	t.F_mass = {0.25, 0.30, 0.33, 0.34, 0.27, 0.32, 0.36, 0.38};
	t.F_iso = {0.001, 0.002, 0.003, 0.0032, 0.0012, 0.0024, 0.0036, 0.004,	0,	0,     0,      0,
		   0,	  0,	 0,	0,	0.002,	0.0025, 0.004,	0.0045, 0.0022, 0.003, 0.0048, 0.0055};
	return t;
}

void runSyntheticTableChecks()
{
	const ssp::Table t = syntheticTable();
	check(ssp::validate(t).empty(), "synthetic table is valid");
	const ssp::DeviceTable dt(t);
	const ssp::View v = dt.hostView();

	// Node exactness and interior values against the oracle.
	bool nodes_exact = true;
	for (int iA = 0; iA < 4; ++iA) {
		nodes_exact = nodes_exact && v.mass(t.ages[iA], 0.01) == t.F_mass[iA] && v.mass(t.ages[iA], 0.02) == t.F_mass[4 + iA];
	}
	check(nodes_exact, "response is exact at the age/metallicity nodes");
	double max_rel = 0.0;
	for (double const a_Gyr : {1.0, 1.37, 2.0, 3.999999, 4.0, 4.0000001, 5.5, 7.9, 8.0}) {
		for (double const Z : {0.01, 0.0125, 0.015, 0.02}) {
			for (int c = 0; c < 4; ++c) {
				const double got = (c == 0) ? v.mass(a_Gyr * kGyr, Z) : v.iso(c - 1, a_Gyr * kGyr, Z);
				const long double ref = oracle(c, a_Gyr * kGyr, Z);
				const double err = (ref == 0.0L) ? std::abs(got) : static_cast<double>(std::abs((got - ref) / ref));
				max_rel = std::max(max_rel, err);
			}
		}
	}
	check(max_rel < 1.0e-14, std::format("interior values match the independent oracle (max rel err {:.3e})", max_rel));
	check(v.iso(1, 5.0 * kGyr, 0.015) == 0.0 && v.iso(1, 1.0 * kGyr, 0.01) == 0.0, "zero-yield isotope returns exactly zero");

	// Domain: no extrapolation in age or metallicity; one-node Z tables require exact Z.
	check(!v.inDomain(0.999 * kGyr, 0.015) && !v.inDomain(8.001 * kGyr, 0.015) && !v.inDomain(5.0 * kGyr, 0.0099) && !v.inDomain(5.0 * kGyr, 0.021) &&
		  v.inDomain(8.0 * kGyr, 0.02) && v.inDomain(1.0 * kGyr, 0.01),
	      "age/metallicity domain is closed and not extrapolated");
	{
		ssp::Table t1 = t;
		t1.metallicities = {0.015};
		t1.F_mass.resize(4);
		t1.F_iso = {0.001, 0.002, 0.003, 0.0032, 0, 0, 0, 0, 0.002, 0.0025, 0.004, 0.0045};
		const ssp::DeviceTable d1(t1);
		check(d1.hostView().inDomain(5.0 * kGyr, 0.015) && !d1.hostView().inDomain(5.0 * kGyr, 0.0150001), "single-Z table requires the exact Z");
	}

	// Monotone increments, zero-width interval, and telescoping over a fine partition crossing two nodes.
	{
		const double Z = 0.015;
		const double a0 = 1.5 * kGyr;
		const double a1 = 6.5 * kGyr;
		const int n = 10007;
		double sum = 0.0;
		bool monotone = true;
		double prev = v.mass(a0, Z);
		for (int k = 1; k <= n; ++k) {
			const double a = (k == n) ? a1 : a0 + ((a1 - a0) * k / n);
			const double f = v.mass(a, Z);
			monotone = monotone && (f >= prev);
			sum += f - prev;
			prev = f;
		}
		check(monotone, "floating-point response is monotone over 10007 sub-intervals crossing two nodes");
		check(std::abs(sum - (v.mass(a1, Z) - v.mass(a0, Z))) < 1.0e-15, "partitioned increments telescope to the single-interval increment");
		check(v.mass(a0, Z) - v.mass(a0, Z) == 0.0, "zero-width interval returns zero");
	}

	// Stable increments (used by the return): relative accuracy ~eps even for short intervals, non-negative, additive.
	{
		const double eps = std::numeric_limits<double>::epsilon();
		double worst = 0.0;
		bool nonneg = true;
		const std::array<std::pair<double, double>, 6> intervals = {{{1.0 * kGyr, 1.0 * kGyr + 1.0e12},
									     {4.0 * kGyr - 1.0e12, 4.0 * kGyr + 3.0e12},
									     {1.5 * kGyr, 6.5 * kGyr},
									     {2.0 * kGyr, 4.0 * kGyr},
									     {7.9 * kGyr, 8.0 * kGyr},
									     {3.0 * kGyr, 3.0 * kGyr + 1.0e9}}};
		for (auto const &[lo, hi] : intervals) {
			for (double const Zq : {0.01, 0.015, 0.02}) {
				for (int c = 0; c < 4; ++c) {
					const double got = (c == 0) ? v.massIncrement(lo, hi, Zq) : v.isoIncrement(c - 1, lo, hi, Zq);
					const long double ref = oracleIncrement(c, lo, hi, Zq);
					nonneg = nonneg && got >= 0.0;
					if (ref != 0.0L) {
						worst = std::max(worst, static_cast<double>(std::abs((got - ref) / ref)));
					} else {
						nonneg = nonneg && got == 0.0;
					}
				}
			}
		}
		check(worst < 32.0 * eps && nonneg,
		      std::format("stable increments match the oracle increments to {:.3e} relative (bound 32 eps) and are non-negative", worst));
		// The cancellation form F(a1) - F(a0) is much less accurate for a short interval (shown for reference).
		const double lo = 4.0 * kGyr - 1.0e12;
		const double hi = lo + 1.0e12;
		const long double ref = oracleIncrement(0, lo, hi, 0.015);
		const auto err_cancel = static_cast<double>(std::abs(((v.mass(hi, 0.015) - v.mass(lo, 0.015)) - ref) / ref));
		const auto err_stable = static_cast<double>(std::abs((v.massIncrement(lo, hi, 0.015) - ref) / ref));
		check(err_stable <= err_cancel || err_stable < 32.0 * eps,
		      std::format("short interval: stable increment rel. error {:.3e}, cancellation form {:.3e}", err_stable, err_cancel));
		// Additivity over a partition crossing two nodes.
		double sum = 0.0;
		const int n = 10007;
		const double a0 = 1.5 * kGyr;
		const double a1 = 6.5 * kGyr;
		for (int k = 0; k < n; ++k) {
			const double x0 = a0 + ((a1 - a0) * k / n);
			const double x1 = (k + 1 == n) ? a1 : a0 + ((a1 - a0) * (k + 1) / n);
			sum += v.massIncrement(x0, x1, 0.015);
		}
		const double whole = v.massIncrement(a0, a1, 0.015);
		check(std::abs(sum - whole) <= n * 8.0 * eps * whole,
		      std::format("partitioned stable increments add up to the single increment (rel diff {:.3e}, bound n 8 eps = {:.3e})",
				  std::abs(sum - whole) / whole, n * 8.0 * eps));
		check(v.massIncrement(a0, a0, 0.015) == 0.0, "zero-width stable increment is exactly zero");
	}

	// Validation errors name the violated property.
	const auto expect_error = [](const ssp::Table &bad, std::string const &needle, std::string const &label) {
		const std::string err = ssp::validate(bad);
		check(err.find(needle) != std::string::npos, std::format("validation rejects {}: \"{}\"", label, err));
	};
	{
		ssp::Table b = t;
		b.F_mass[2] = 0.29;
		expect_error(b, "F_mass decreases", "a non-monotone F_mass");
	}
	{
		ssp::Table b = t;
		b.F_iso[16 + 1] = 0.06; // O16 at Z node 0, age node 1
		expect_error(b, "isotope returns exceed the total returned mass between", "isotope returns above the mass return");
	}
	{
		ssp::Table b = t;
		b.F_iso[1] = 0.0005; // C12 decreases
		expect_error(b, "F_C12 decreases", "a decreasing isotope response");
	}
	{
		ssp::Table b = t;
		b.F_mass[7] = 1.2;
		expect_error(b, "outside [0, 1]", "F_mass above one");
	}
	{
		ssp::Table b = t;
		b.ages[2] = b.ages[1];
		expect_error(b, "strictly increasing", "non-increasing age nodes");
	}
	{
		ssp::Table b = t;
		b.F_mass.pop_back();
		expect_error(b, "expected nZ * nA", "a wrongly sized table");
	}
	{
		ssp::Table b = t;
		b.F_iso[5] = 0.0024000001;
		check(ssp::hash(b) != ssp::hash(t) && ssp::hash(t) == ssp::hash(syntheticTable()), "model hash identifies the exact table values");
	}
}

//-------------------- external response importer --------------------
constexpr double kMyr = 3.15576e13; // s (Julian year, the age unit of format /1)
//-------------------- Independent oracle of the external fixture: closed-form node values --------------------

constexpr std::array<double, 3> kOracleAgesMyr{450.0, 500.0, 600.0};
constexpr std::array<double, 3> kOracleMass{0.0, 0.019882613946122507, 0.028114737045242366};
constexpr std::array<double, 3> kOracleHe4{0.0, 0.00085708124409865187, 0.0011906681467919785};
constexpr std::array<double, 3> kOracleC12{0.0, 0.00011715330770931294, 0.00016706909540976412};
constexpr std::array<double, 3> kOracleN14{0.0, 9.7117003315347317e-05, 0.00013059794128823007};
auto readFile(std::string const &path) -> std::string
{
	std::string bytes;
	const std::string err = ssp::readAndBroadcastBytes(path, bytes);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(err.empty(), err.c_str());
	return bytes;
}

auto replaceOnce(std::string text, std::string const &from, std::string const &to, std::string const &what) -> std::string
{
	const auto pos = text.find(from);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(pos != std::string::npos && text.find(from, pos + 1) == std::string::npos,
					 ("test mutation \"" + what + "\": anchor not found exactly once").c_str());
	return text.replace(pos, from.size(), to);
}

// Replace the first occurrence of `from` after the first occurrence of `anchor`.
auto replaceAfter(std::string text, std::string const &anchor, std::string const &from, std::string const &to, std::string const &what) -> std::string
{
	const auto a = text.find(anchor);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(a != std::string::npos, ("test mutation \"" + what + "\": anchor not found").c_str());
	const auto pos = text.find(from, a + anchor.size());
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(pos != std::string::npos, ("test mutation \"" + what + "\": value not found").c_str());
	return text.replace(pos, from.size(), to);
}

// Correction B1 reproduction: two extra untracked isotopes with finite rows [0, 1e308, 1e308]; tracked rows unchanged.
auto overflowUntracked(std::string const &bytes) -> std::string
{
	std::string const t = replaceOnce(bytes, "    \"n14\"\n  ],", "    \"n14\",\n    \"Xe132\",\n    \"Xe134\"\n  ],", "overflow names");
	return replaceOnce(t, "      0.00013059794128823161\n    ]\n  ],",
			   "      0.00013059794128823161\n    ],\n    [0.0, 1e+308, 1e+308],\n    [0.0, 1e+308, 1e+308]\n  ],", "overflow rows");
}
//-------------------- pure: importer contract --------------------

auto runPure() -> int
{
	const amrex::ParmParse pe("old_agb.external");
	std::string file;
	std::string pin_text;
	std::string ack;
	pe.get("file", file);
	pe.get("file_fnv1a64", pin_text);
	pe.get("acknowledge_qualification", ack);
	const std::string bytes = readFile(file);
	std::uint64_t pin = 0;
	check(ssp::parseUnsignedDecimal(pin_text, pin) && ssp::fnv1a64(bytes) == pin,
	      std::format("fixture bytes ({} B) have FNV-1a 64 {} = input pin {} (independent Python value 7060213700752604833)", bytes.size(),
			  ssp::fnv1a64(bytes), pin_text));
	check(ssp::fnv1a64("") == 0xcbf29ce484222325ULL && ssp::fnv1a64("a") == 0xaf63dc4c8601ec8cULL, R"(FNV-1a 64 reference values ("" and "a"))");

	const std::vector<std::string> tracked{"C12", "N14"};
	const ssp::ExternalResponse r = ssp::parseExternalResponse(bytes, tracked, ack);
	check(r.error.empty(), std::format("fixture accepted: \"{}\"", r.error));
	if (!r.error.empty()) {
		return 1;
	}
	ssp::Table const &t = r.table;
	check(t.model_id == ssp::external_model_name && t.isotopes == tracked && t.nA() == 3 && t.nZ() == 1 && t.metallicities[0] == 0.02 &&
		  r.file_isotopes == 3 && r.qualification == "synthetic_validation_only",
	      "projection: model id, tracked isotopes in tracked order, 3 age nodes, one Z node 0.02, 3 isotopes in the file");
	bool ages_ok = true;
	double worst = 0.0;
	for (int k = 0; k < 3; ++k) {
		ages_ok = ages_ok && t.ages[k] == kOracleAgesMyr[k] * kMyr;
		for (auto const &[got, ref] :
		     {std::pair{t.mass(0, k), kOracleMass[k]}, std::pair{t.iso(0, 0, k), kOracleC12[k]}, std::pair{t.iso(1, 0, k), kOracleN14[k]}}) {
			worst = std::max(worst, (ref == 0.0) ? std::abs(got) : std::abs(got - ref) / ref);
		}
	}
	check(ages_ok, "age nodes = 450, 500, 600 Myr x 3.15576e13 s exactly (seconds)");
	check(worst < 1.0e-12, std::format("node values of F_mass, F_C12, F_N14 match the closed-form oracle (max rel {:.3e} < 1e-12)", worst));
	const double rem = kOracleMass[2] - kOracleC12[2] - kOracleN14[2];
	check(std::abs(r.untracked_last - rem) <= 1.0e-12 * rem,
	      std::format("untracked remainder at 600 Myr = F_mass - F_C12 - F_N14 = {:.6e} (He-4 and everything not listed)", r.untracked_last));
	{
		const auto r2 = ssp::parseExternalResponse(bytes, {"n14", "c12"}, ack);
		check(r2.error.empty() && r2.table.isotopes == std::vector<std::string>{"n14", "c12"} && r2.table.iso(0, 0, 2) == t.iso(1, 0, 2) &&
			  r2.table.iso(1, 0, 2) == t.iso(0, 0, 2),
		      "case-insensitive selection keeps the tracked spelling and order");
		const auto r3 = ssp::parseExternalResponse(bytes, {"He4", "C12", "N14"}, ack);
		check(r3.error.empty() && std::abs(r3.table.iso(0, 0, 2) - kOracleHe4[2]) <= 1.0e-12 * kOracleHe4[2],
		      "He4 can be tracked as well (oracle node value)");
	}
	{
		ssp::Table u = t;
		u.provenance.clear();
		ssp::Table v = t;
		v.provenance += "x";
		check(ssp::hash(u) != ssp::hash(t) && ssp::hash(v) != ssp::hash(t) && !t.provenance.empty() &&
			  t.provenance.find(std::format("file_fnv1a64={}:{};", std::to_string(pin).size(), pin)) != std::string::npos,
		      "the provenance (file pin, qualification, Z) is part of the model hash; a synthetic table has none");
	}
	// Pin syntax.
	{
		std::uint64_t v = 0;
		const bool ok = ssp::parseUnsignedDecimal("18446744073709551615", v) && v == std::numeric_limits<std::uint64_t>::max() &&
				!ssp::parseUnsignedDecimal("18446744073709551616", v) && !ssp::parseUnsignedDecimal("-1", v) &&
				!ssp::parseUnsignedDecimal("+1", v) && !ssp::parseUnsignedDecimal("", v) && !ssp::parseUnsignedDecimal("12a", v) &&
				!ssp::parseUnsignedDecimal(" 1", v) && !ssp::parseUnsignedDecimal("0x10", v) && ssp::parseUnsignedDecimal("0", v) && v == 0;
		check(ok, "pin syntax: unsigned decimal up to 2^64 - 1; sign, blank, hex, overflow and junk rejected");
	}

	// JSON numbers: the accepted set is "a normal double, or a zero written as zero", decided on the converted value and
	// the text so that it does not depend on how the C++ standard library reports underflow (libc++ fails the extraction,
	// libstdc++ returns the subnormal or zero). The first block goes through the real conversion; the second calls the
	// rule with the (value, text) pairs a library that does not fail on underflow hands to it.
	{
		namespace ex = ssp::external;
		constexpr double dmin = std::numeric_limits<double>::min();
		constexpr double dmax = std::numeric_limits<double>::max();
		const auto accepted = [](std::string const &text, double expect) {
			try {
				return std::bit_cast<std::uint64_t>(ex::num(YAML::Load(text), "x")) == std::bit_cast<std::uint64_t>(expect);
			} catch (ex::Error const &) {
				return false;
			}
		};
		const auto rejected = [](std::string const &text) {
			try {
				static_cast<void>(ex::num(YAML::Load(text), "x"));
			} catch (ex::Error const &e) {
				return std::string(e.what()) == "x = " + text + " is not representable as a normal finite double";
			}
			return false;
		};
		const bool zeros =
		    accepted("0", 0.0) && accepted("-0.0", -0.0) && accepted("0e5", 0.0) && accepted("0.000e-999", 0.0) && accepted("-0e-400", -0.0);
		const bool normal_edges = accepted("2.2250738585072014e-308", dmin) && accepted("-2.2250738585072014e-308", -dmin) &&
					  accepted("1.7976931348623157e308", dmax) && accepted("-1.7976931348623157e308", -dmax) &&
					  accepted("1e-307", 1.0e-307);
		const bool subnormal = rejected("1e-320") && rejected("-1e-320") && rejected("4.9e-324") && rejected("-4.9e-324") &&
				       rejected("2.2250738585072011e-308") && rejected("-2.2250738585072011e-308");
		const bool underflow = rejected("1e-400") && rejected("-1e-400") && rejected("0.0001e-400");
		const bool overflow = rejected("1e400") && rejected("-1e400") && rejected("1.7976931348623159e308");
		check(zeros && normal_edges && subnormal && underflow && overflow,
		      std::format("JSON numbers: zeros written as zero and +-DBL_MIN / +-DBL_MAX are read exactly; non-zero subnormal, underflowing and "
				  "overflowing text is rejected as not representable (zeros {}, normal edges {}, subnormal {}, underflow {}, overflow {})",
				  zeros, normal_edges, subnormal, underflow, overflow));
		const double below_min = std::nextafter(dmin, 0.0);
		const double denorm = std::numeric_limits<double>::denorm_min();
		const bool rule = !ex::normalOrWrittenZero(0x1.fap-1064, "1e-320") && !ex::normalOrWrittenZero(-0x1.fap-1064, "-1e-320") &&
				  !ex::normalOrWrittenZero(denorm, "4.9e-324") && !ex::normalOrWrittenZero(-denorm, "-4.9e-324") &&
				  !ex::normalOrWrittenZero(below_min, "2.2250738585072011e-308") && !ex::normalOrWrittenZero(0.0, "1e-400") &&
				  !ex::normalOrWrittenZero(-0.0, "-1e-400") && !ex::normalOrWrittenZero(0.0, "0.0001E-400") &&
				  ex::normalOrWrittenZero(0.0, "0") && ex::normalOrWrittenZero(-0.0, "-0.0") && ex::normalOrWrittenZero(0.0, "0e5") &&
				  ex::normalOrWrittenZero(0.0, "0.000E-999") && ex::normalOrWrittenZero(dmin, "2.2250738585072014e-308") &&
				  ex::normalOrWrittenZero(-dmin, "-2.2250738585072014e-308") && ex::normalOrWrittenZero(dmax, "1.7976931348623157e308") &&
				  ex::normalOrWrittenZero(1.0, "1");
		check(rule, "JSON numbers: the value/text rule rejects subnormal values and zeros from non-zero text when the conversion itself reports no "
			    "error, and accepts written zeros and the normal range including +-DBL_MIN");

		// The conversion runs with the floating-point traps off (see num). The environment the caller had must be back
		// afterwards: the trap mask, and the exception flags as they were (nothing the conversion raised, nothing lost).
		// Checked for an accepted number, for text the conversion itself rejects (a YAML exception inside the guarded
		// region: overflow; text that is not a number) and for text rejected after it by the range rule (on libstdc++
		// the subnormal and underflow cases; libc++ rejects those in the conversion too), with no trap, each single
		// trap and all traps enabled, and with flags already raised. Only flags whose trap is off are raised here: a
		// raised flag with its trap on cannot be produced without taking the trap.
		{
			const amrex::FPExcept entry_mask = amrex::getFPExcept();
			std::fexcept_t entry_flags{};
			static_cast<void>(std::fegetexceptflag(&entry_flags, FE_ALL_EXCEPT));
			static_cast<void>(amrex::setFPExcept(amrex::FPExcept::all));
			const bool masks_supported = amrex::getFPExcept() == amrex::FPExcept::all;
			struct Text {
				const char *text;
				bool accept;
			};
			const std::array<Text, 8> texts{{{.text = "1.5", .accept = true},
							 {.text = "0", .accept = true},
							 {.text = "1e400", .accept = false},
							 {.text = "-1e400", .accept = false},
							 {.text = "1x2", .accept = false},
							 {.text = "1e-320", .accept = false},
							 {.text = "1e-400", .accept = false},
							 {.text = "2.5e-1", .accept = true}}};
			const std::array<amrex::FPExcept, 5> masks{amrex::FPExcept::none, amrex::FPExcept::invalid, amrex::FPExcept::zero,
								   amrex::FPExcept::overflow, amrex::FPExcept::all};
			// The <cfenv> flag macros are ints; the sets are combined as unsigned values.
			const auto bits = [](const int flags) { return static_cast<unsigned>(flags); };
			const std::array<unsigned, 4> raised{0U, bits(FE_INEXACT), bits(FE_UNDERFLOW) | bits(FE_INEXACT),
							     bits(FE_INVALID) | bits(FE_DIVBYZERO) | bits(FE_OVERFLOW) | bits(FE_INEXACT)};
			int cases = 0;
			int wrong_outcome = 0;
			int wrong_mask = 0;
			int wrong_flags = 0;
			for (const amrex::FPExcept mask : masks) {
				if (!masks_supported && mask != amrex::FPExcept::none) {
					continue;
				}
				unsigned trapped = 0U;
				trapped |= amrex::any(mask & amrex::FPExcept::invalid) ? bits(FE_INVALID) : 0U;
				trapped |= amrex::any(mask & amrex::FPExcept::zero) ? bits(FE_DIVBYZERO) : 0U;
				trapped |= amrex::any(mask & amrex::FPExcept::overflow) ? bits(FE_OVERFLOW) : 0U;
				for (const unsigned want : raised) {
					const unsigned preset = want & ~trapped;
					for (Text const &t : texts) {
						static_cast<void>(amrex::setFPExcept(amrex::FPExcept::none));
						static_cast<void>(std::feclearexcept(FE_ALL_EXCEPT));
						static_cast<void>(std::feraiseexcept(static_cast<int>(preset)));
						const unsigned flags_before = bits(std::fetestexcept(FE_ALL_EXCEPT));
						static_cast<void>(amrex::setFPExcept(mask));
						bool was_accepted = false;
						try {
							static_cast<void>(ex::num(YAML::Load(t.text), "x"));
							was_accepted = true;
						} catch (ex::Error const &) {
							was_accepted = false;
						}
						const amrex::FPExcept mask_after = amrex::getFPExcept();
						const unsigned flags_after = bits(std::fetestexcept(FE_ALL_EXCEPT));
						++cases;
						wrong_outcome += (was_accepted == t.accept) ? 0 : 1;
						wrong_mask += (mask_after == mask) ? 0 : 1;
						wrong_flags += (flags_after == flags_before && (flags_before & preset) == preset) ? 0 : 1;
					}
				}
			}
			static_cast<void>(amrex::setFPExcept(amrex::FPExcept::none));
			static_cast<void>(std::fesetexceptflag(&entry_flags, FE_ALL_EXCEPT));
			static_cast<void>(amrex::setFPExcept(entry_mask));
			const bool entry_restored = amrex::getFPExcept() == entry_mask;
			check(cases > 0 && wrong_outcome == 0 && wrong_mask == 0 && wrong_flags == 0 && entry_restored,
			      std::format("JSON numbers: the conversion leaves the trap mask and the exception flags as it found them, for accepted and "
					  "rejected text ({} cases: {} with a wrong outcome, {} with a changed trap mask, {} with changed flags; trap masks "
					  "{} on this platform; the test's entry mask {} is {})",
					  cases, wrong_outcome, wrong_mask, wrong_flags, masks_supported ? "can be set" : "cannot be set",
					  static_cast<int>(entry_mask), entry_restored ? "restored" : "not restored"));
		}
	}

	// ---- Mutated documents: each must be rejected for its stated reason ----
	struct Case {
		std::string name;
		std::string text;
		std::vector<std::string> tracked;
		std::string ack;
		std::string reason;
	};
	const std::string q = R"("physical_qualification": "synthetic_validation_only")";
	const std::string mass_row = "\"F_mass\": [\n    0.0,\n    0.019882613946122757,\n    0.02811473704524268\n  ]";
	const std::string he4_row = "[\n      0.0,\n      0.0008570812440986562,\n      0.0011906681467919898\n    ]";
	std::vector<Case> cases;
	const auto add = [&](std::string name, std::string text, std::string reason) {
		cases.push_back(Case{.name = std::move(name), .text = std::move(text), .tracked = tracked, .ack = ack, .reason = std::move(reason)});
	};
	// Syntax (strict JSON before any value is read).
	add("trailing garbage", bytes + "x", "trailing content after the JSON object");
	add("second YAML document", bytes + "---\n{}\n", "trailing content after the JSON object");
	add("NaN token", replaceOnce(bytes, "\"Z\": 0.02", "\"Z\": NaN", "nan"), "JSON syntax error");
	add("YAML .nan", replaceOnce(bytes, "\"Z\": 0.02", "\"Z\": .nan", "dotnan"), "JSON syntax error");
	add("hex number", replaceOnce(bytes, "\"Z\": 0.02", "\"Z\": 0x1", "hex"), "JSON syntax error");
	add("single-quoted string", replaceOnce(bytes, R"("Z_provenance": ")", "\"Z_provenance\": '", "squote"), "JSON syntax error");
	add("YAML block document", "format: x\n", "the document must be one JSON object");
	add("unterminated", bytes.substr(0, bytes.size() / 2), "JSON syntax error");
	{
		std::string nul = bytes;
		nul.insert(10, 1, '\0');
		add("embedded NUL", nul, "embedded NUL byte at offset 10");
	}
	add("duplicate key", replaceOnce(bytes, "\"Z\": 0.02,", "\"Z\": 0.02,\n  \"Z\": 0.02,", "dupkey"), "map keys must be unique");
	add("duplicate key via escape", replaceOnce(bytes, "\"Z\": 0.02,", "\"Z\": 0.02,\n  \"\\u005a\": 0.02,", "dupesc"), "map keys must be unique");
	add("unknown key", replaceOnce(bytes, "\"Z\": 0.02,", "\"Z\": 0.02,\n  \"extra\": 1,", "unknown"), "unexpected key \"extra\"");
	add("missing key", replaceOnce(bytes, "\"Z_provenance\":", "\"Z_prov\":", "missing"), "export.Z_provenance is missing");
	add("quoted number", replaceOnce(bytes, "\"Z\": 0.02", R"("Z": "0.02")", "qnum"), "Z must be a JSON number");
	add("subnormal number", replaceAfter(bytes, mass_row.substr(0, 12), "0.019882613946122757", "1e-320", "subnormal"),
	    "F_mass[1] = 1e-320 is not representable as a normal finite double");
	add("negative subnormal number", replaceAfter(bytes, mass_row.substr(0, 12), "0.019882613946122757", "-4.9e-324", "negsubnormal"),
	    "F_mass[1] = -4.9e-324 is not representable as a normal finite double");
	add("underflowing number", replaceAfter(bytes, mass_row.substr(0, 12), "0.019882613946122757", "1e-400", "underflow"),
	    "F_mass[1] = 1e-400 is not representable as a normal finite double");
	add("overflowing number", replaceAfter(bytes, mass_row.substr(0, 12), "0.019882613946122757", "1e400", "overflow"),
	    "is not representable as a normal finite double");
	// Declarations of format /1.
	add("format /2", replaceOnce(bytes, "death-time-response/1", "death-time-response/2", "fmt"), "only \"quokka-old-ssp-agb-death-time-response/1\"");
	add("normalization", replaceOnce(bytes, "per unit SSP birth mass;", "per unit SSP current mass;", "norm"), "normalization differs");
	add("release model", replaceOnce(bytes, "released at death", "released by winds", "release"), "release_model differs");
	add("covers", replaceOnce(bytes, "AGB channel only", "All channels", "covers"), "covers differs");
	add("survival note", replaceOnce(bytes, "1 - F_mass is not", "1 - F_mass is", "notsurv"), "not_a_survival_fraction differs");
	add("age origin", replaceOnce(bytes, "F(a0) = 0, deaths", "F(a0) free, deaths", "origin"), "age_origin differs");
	add("interval rule", replaceOnce(bytes, "deaths in (a1, a2]", "deaths in [a1, a2)", "interval"), "interval_rule differs");
	add("interpolation", replaceOnce(bytes, "linear in age between nodes", "cubic in age between nodes", "interp"), "interpolation_contract differs");
	// Qualification.
	add("blocked", replaceOnce(bytes, q, R"("physical_qualification": "blocked")", "blocked"), "physical_qualification = \"blocked\"");
	add("unknown qualification", replaceOnce(bytes, q, R"("physical_qualification": "qualified")", "unknownq"), "is not one of");
	add("inconsistent qualification", replaceOnce(bytes, q, R"("physical_qualification": "declared_complete_unverified")", "inconsq"),
	    "is inconsistent with the declared statuses");
	cases.push_back(Case{.name = "acknowledgement mismatch",
			     .text = bytes,
			     .tracked = tracked,
			     .ack = "declared_complete_unverified",
			     .reason = "the acknowledgement must repeat the label exactly"});
	cases.push_back(
	    Case{.name = "empty acknowledgement", .text = bytes, .tracked = tracked, .ack = "", .reason = "the acknowledgement must repeat the label exactly"});
	add("age jump", replaceOnce(bytes, "\"age_jumps\": []", "\"age_jumps\": [{}]", "jump"), "age_jumps is not empty");
	// Provenance.
	add("Q_mass null",
	    replaceOnce(bytes,
			"\"q_mass\": {\n    \"source\": \"scripts/old_ssp/tests/fixtures/legacy/synthetic_qmass.csv\",\n    \"sha256\": "
			"\"c682510f95c09c10f1d7567ef583eba2b91131601aed50aa8395fa00aab21c54\",\n    \"status\": \"synthetic\"\n  }",
			"\"q_mass\": null", "qnull"),
	    "q_mass is null");
	add("F_mass null", replaceOnce(bytes, mass_row, "\"F_mass\": null", "fnull"), "F_mass is null");
	add("Q_mass absent status", replaceOnce(bytes, "\"status\": \"synthetic\"\n  }", "\"status\": \"absent\"\n  }", "qabsent"), "q_mass.status");
	add("bad sha256", replaceOnce(bytes, "d0244e173a4ec72810513814f30306f70a2e406ead4ea18c13beae286d6d0328", "d0244e17", "sha"),
	    "is not a lowercase hexadecimal SHA-256 digest");
	add("uppercase sha256",
	    replaceOnce(bytes, "d0244e173a4ec72810513814f30306f70a2e406ead4ea18c13beae286d6d0328",
			"D0244E173A4EC72810513814F30306F70A2E406EAD4EA18C13BEAE286D6D0328", "shaU"),
	    "is not a lowercase hexadecimal SHA-256 digest");
	add("blank Z provenance",
	    replaceOnce(bytes, R"("Z_provenance": "synthetic fixture: the lifetime and yield fixtures are labelled Z = 0.02")", R"("Z_provenance": "  ")",
			"zprov"),
	    "Z_provenance must be a non-blank string");
	add("IMF range below the AGB domain", replaceOnce(bytes, "\"m_max\": 120.0", "\"m_max\": 7.0", "imf"), "lies outside the declared full IMF range");
	add("IMF missing key", replaceOnce(bytes, "\"alpha\": 2.35", "\"gamma\": 2.35", "imfkey"), "imf.alpha is missing");
	add("lifetime domain", replaceOnce(bytes, "\"domain_Msun\": [\n      1.0,", "\"domain_Msun\": [\n      2.0,", "ltdom"),
	    "lifetimes.domain_Msun must be");
	add("pointwise budget failed", replaceOnce(bytes, "\"ok\": true,\n    \"method\"", "\"ok\": false,\n    \"method\"", "pb"),
	    "pointwise_budget.ok is false");
	add("segment budget failed", replaceOnce(bytes, "\"ok\": true\n    },\n    {", "\"ok\": false\n    },\n    {", "sb"),
	    "does not record a passed budget");
	// Numeric nodes of the whole export (He-4 is not tracked here: validated before projection).
	add("Z = 1", replaceOnce(bytes, "\"Z\": 0.02", "\"Z\": 1.0", "z1"), "Z = 1 must lie in [0, 1)");
	add("negative Z", replaceOnce(bytes, "\"Z\": 0.02", "\"Z\": -0.02", "zneg"), "must lie in [0, 1)");
	add("ages not increasing", replaceAfter(bytes, "\"ages_s\": [", "1.57788e+16", "1.420092e+16", "ages"), "strictly increasing");
	add("negative untracked He-4",
	    replaceOnce(bytes, he4_row, "[\n      0.0,\n      -0.0008570812440986562,\n      0.0011906681467919898\n    ]", "he4neg"),
	    "F_he4 is negative at age node 1");
	add("decreasing untracked He-4",
	    replaceOnce(bytes, he4_row, "[\n      0.0,\n      0.0011906681467919898,\n      0.0008570812440986562\n    ]", "he4dec"),
	    "F_he4 decreases between age nodes 1 and 2");
	add("nonzero first node", replaceOnce(bytes, he4_row, "[\n      1e-9,\n      0.0008570812440986562,\n      0.0011906681467919898\n    ]", "he4first"),
	    "F_he4 at the first age node");
	add("untracked node budget", replaceOnce(bytes, he4_row, "[\n      0.0,\n      0.0008570812440986562,\n      0.028\n    ]", "he4node"),
	    "sum of all isotope F");
	add("untracked species above F_mass", replaceOnce(bytes, he4_row, "[\n      0.0,\n      0.0008570812440986562,\n      0.0285\n    ]", "he4above"),
	    "F_he4 (0.0285) exceeds F_mass (0.02811473704524268) at age node 2");
	// Correction B1: two finite untracked rows whose sum (and any sum-scaled tolerance) overflows; tracked rows unchanged.
	add("untracked overflow", overflowUntracked(bytes), "F_Xe132 (1e+308) exceeds F_mass (0.019882613946122757) at age node 1");
	add("untracked segment budget", replaceOnce(bytes, he4_row, "[\n      0.0,\n      0.0001,\n      0.0275\n    ]", "he4seg"), "isotope returns (");
	add("F_mass above 1", replaceOnce(bytes, mass_row, "\"F_mass\": [\n    0.0,\n    0.5,\n    1.5\n  ]", "fm1"), "exceeds 1");
	add("shape mismatch", replaceOnce(bytes, mass_row, "\"F_mass\": [\n    0.0,\n    0.019882613946122757\n  ]", "shape"), "shape mismatch");
	// Names.
	add("names equal up to case", replaceOnce(bytes, "\"he4\",\n    \"c12\"", "\"C12\",\n    \"c12\"", "dupname"), "are the same up to case");
	cases.push_back(Case{
	    .name = "tracked absent", .text = bytes, .tracked = {"C12", "O16"}, .ack = ack, .reason = "absent from the export (never filled with zeros): O16"});
	cases.push_back(Case{.name = "tracked twice",
			     .text = bytes,
			     .tracked = {"C12", "c12"},
			     .ack = ack,
			     .reason = R"(tracked isotopes "C12" and "c12" are the same up to case)"});
	const std::string excl_anchor = "\"refinement\": {";
	const auto with_excluded = [&](std::string const &species) {
		return replaceOnce(bytes, excl_anchor,
				   R"("excluded_species": {"file": "x.json", "sha256": ")" + std::string(64, 'a') + R"(", "species": [)" + species +
				       "], \"reason\": \"negative tabulated totals\"},\n  " + excl_anchor,
				   "excluded");
	};
	cases.push_back(Case{.name = "tracked excluded",
			     .text = with_excluded("\"O16\""),
			     .tracked = {"C12", "o16"},
			     .ack = ack,
			     .reason = "tracked isotope o16 is excluded by the export (negative tabulated totals)"});
	add("excluded also exported", with_excluded("\"C12\""), "is both an exported isotope and an excluded species");
	add("excluded names ambiguous", with_excluded(R"("o16", "O16")"), R"(excluded species "o16" and "O16" are the same up to case)");
	{
		// A valid excluded list that does not touch the tracked isotopes is accepted.
		const auto rx = ssp::parseExternalResponse(with_excluded("\"o16\""), tracked, ack);
		check(rx.error.empty(), std::format("an unrelated excluded species is accepted: \"{}\"", rx.error));
	}
	for (auto const &c : cases) {
		const ssp::ExternalResponse rc = ssp::parseExternalResponse(c.text, c.tracked, c.ack);
		check(!rc.error.empty() && rc.error.find(c.reason) != std::string::npos,
		      std::format("rejected: {} -> \"{}\"", c.name, rc.error.substr(0, std::min<std::size_t>(rc.error.size(), 220))));
	}
	amrex::Print() << std::format("[{}] {} mutated documents checked\n", kTag, cases.size());
	return 0;
}
} // namespace

auto problem_main() -> int
{
	const amrex::ParmParse pp("problem");
	std::string mode;
	pp.get("mode", mode);
	// The FP traps of this process as set by amrex.fpe_trap_* (the CTest cases with traps require this line).
	const amrex::FPExcept fpx = amrex::getFPExcept();
	amrex::Print() << std::format("[{}] FP traps: invalid {} zero {} overflow {}\n", kTag, amrex::any(fpx & amrex::FPExcept::invalid) ? 1 : 0,
				      amrex::any(fpx & amrex::FPExcept::zero) ? 1 : 0, amrex::any(fpx & amrex::FPExcept::overflow) ? 1 : 0);
	if (mode == "synthetic") {
		runSyntheticTableChecks();
	} else if (mode == "external") {
		runPure();
	} else {
		amrex::Abort(std::format("problem.mode = \"{}\" must be synthetic or external", mode));
		std::abort();
	}
	amrex::ParallelDescriptor::ReduceIntMax(g_failures);
	amrex::Print() << std::format("[{}] {} failure(s)\n", kTag, g_failures);
	return (g_failures == 0) ? 0 : 1;
}
