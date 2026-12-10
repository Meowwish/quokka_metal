// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef SSP_RESPONSE_HPP_
#define SSP_RESPONSE_HPP_

/// \file ssp_response.hpp
/// \brief Cumulative continuous-return response of a simple stellar population (SSP), per unit SSP birth mass.
///
/// A response table defines, on nodes in age a [s] and metallicity Z (mass fraction),
///     F_mass(a, Z)  cumulative total returned (ejected) gas mass per unit SSP birth mass, and
///     F_i(a, Z)     cumulative ejected mass of tracked isotope i per unit SSP birth mass (total ejecta, not net yield).
/// The mass returned by one SSP particle over an age interval (a0, a1] is M_birth [F(a1, Z) - F(a0, Z)]. It is
/// evaluated as the integral of the per-segment slopes over the interval (increment()), which avoids the cancellation
/// of two nearly equal cumulative values for short intervals (relative error ~ eps instead of ~ eps F / dF).
///
/// Interpolation: linear in age within an age segment, then linear in Z between the two bracketing Z nodes. Both
/// operations are convex combinations with non-negative weights, so monotonicity and the per-segment isotope budget
/// sum_i dF_i <= dF_mass carry over from the nodes to every sub-interval. Within an age segment the interpolant is
/// limited to [F(node_lo), F(node_hi)] solely to remove a one-ulp overshoot of the floating-point formula; the table
/// itself must already be monotone, so this never hides a negative return.
///
/// Domain: ages in [a_first, a_last] and Z in [Z_first, Z_last] (one Z node: Z must equal it exactly). There is no
/// extrapolation and no clamping: queries outside the domain are errors that callers must reject before modifying state.
///
/// No production SSP response is provided. Two models can be requested explicitly (buildModelFromParmParse()):
///  - the synthetic piecewise-linear validation model, and
///  - an external death-time response file in format /1 (parseExternalResponse()), written offline by a separate
///    export tool that is not part of this header. Importing such a file checks its internal consistency and its
///    declared semantics; it does not certify the stellar physics of the dataset, whose qualification label is the
///    exporting tool's own.

#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "AMReX.H"
#include "AMReX_BLassert.H"
#include "AMReX_GpuContainers.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_ParmParse.H"
#include "AMReX_Print.H"
#include "AMReX_Vector.H"

namespace quokka::ssp_response
{

inline constexpr const char *synthetic_model_name = "synthetic_piecewise_linear";

// Relative tolerance for the per-segment isotope budget sum_i dF_i <= dF_mass (accounts for decimal input rounding).
inline constexpr double isotope_budget_rtol = 1.0e-12;

// Host representation of a response table.
struct Table {
	std::string model_id;		   // model name
	std::string covers;		   // which mass-loss processes F_mass contains (documentation; checked into metadata)
	std::vector<double> ages;	   // [s], strictly increasing, >= 2 nodes
	std::vector<double> metallicities; // strictly increasing, >= 1 node
	std::vector<std::string> isotopes; // tracked isotope names, in the order of the state layout
	std::vector<double> F_mass;	   // [iZ * nA + iA]
	std::vector<double> F_iso;	   // [(i * nZ + iZ) * nA + iA]
	// Canonical identity of an external dataset and its declared policies (file FNV-1a, qualification, survival
	// declaration); hashed only when non-empty, so the synthetic model's hash is unchanged.
	std::string provenance;

	[[nodiscard]] auto nA() const -> int { return static_cast<int>(ages.size()); }
	[[nodiscard]] auto nZ() const -> int { return static_cast<int>(metallicities.size()); }
	[[nodiscard]] auto nIso() const -> int { return static_cast<int>(isotopes.size()); }
	[[nodiscard]] auto mass(int iZ, int iA) const -> double { return F_mass[(static_cast<std::size_t>(iZ) * nA()) + iA]; }
	[[nodiscard]] auto iso(int i, int iZ, int iA) const -> double { return F_iso[((static_cast<std::size_t>(i) * nZ() + iZ) * nA()) + iA]; }
};

// Validate a table. Returns an empty string if valid, otherwise a description of the first violation.
inline auto validate(Table const &t) -> std::string
{
	const int nA = t.nA();
	const int nZ = t.nZ();
	const int nI = t.nIso();
	if (nA < 2) {
		return "at least two age nodes are required";
	}
	if (nZ < 1) {
		return "at least one metallicity node is required";
	}
	if (t.F_mass.size() != static_cast<std::size_t>(nA) * nZ) {
		return std::format("F_mass has {} values, expected nZ * nA = {}", t.F_mass.size(), static_cast<std::size_t>(nA) * nZ);
	}
	if (t.F_iso.size() != static_cast<std::size_t>(nI) * nA * nZ) {
		return std::format("isotope tables have {} values, expected nIso * nZ * nA = {}", t.F_iso.size(), static_cast<std::size_t>(nI) * nA * nZ);
	}
	for (int iA = 0; iA < nA; ++iA) {
		if (!std::isfinite(t.ages[iA]) || t.ages[iA] < 0.0 || (iA > 0 && !(t.ages[iA] > t.ages[iA - 1]))) {
			return std::format("age nodes must be finite, non-negative and strictly increasing (node {})", iA);
		}
	}
	for (int iZ = 0; iZ < nZ; ++iZ) {
		if (!std::isfinite(t.metallicities[iZ]) || t.metallicities[iZ] < 0.0 || t.metallicities[iZ] >= 1.0 ||
		    (iZ > 0 && !(t.metallicities[iZ] > t.metallicities[iZ - 1]))) {
			return std::format("metallicity nodes must lie in [0, 1) and be strictly increasing (node {})", iZ);
		}
	}
	for (int i = 0; i < nI; ++i) {
		for (int j = 0; j < i; ++j) {
			if (t.isotopes[i] == t.isotopes[j]) {
				return std::format("isotope {} is listed twice", t.isotopes[i]);
			}
		}
	}
	for (int iZ = 0; iZ < nZ; ++iZ) {
		for (int iA = 0; iA < nA; ++iA) {
			const double fm = t.mass(iZ, iA);
			if (!std::isfinite(fm) || fm < 0.0 || fm > 1.0) {
				return std::format("F_mass(Z node {}, age node {}) = {} is outside [0, 1]", iZ, iA, fm);
			}
			if (iA > 0 && fm < t.mass(iZ, iA - 1)) {
				return std::format("F_mass decreases between age nodes {} and {} at Z node {} (negative return)", iA - 1, iA, iZ);
			}
			double iso_sum = 0.0;
			double diso_sum = 0.0;
			for (int i = 0; i < nI; ++i) {
				const double fi = t.iso(i, iZ, iA);
				if (!std::isfinite(fi) || fi < 0.0) {
					return std::format("F_{}(Z node {}, age node {}) = {} is negative or not finite", t.isotopes[i], iZ, iA, fi);
				}
				if (iA > 0 && fi < t.iso(i, iZ, iA - 1)) {
					return std::format("F_{} decreases between age nodes {} and {} at Z node {} (negative return)", t.isotopes[i], iA - 1,
							   iA, iZ);
				}
				iso_sum += fi;
				if (iA > 0) {
					diso_sum += fi - t.iso(i, iZ, iA - 1);
				}
			}
			if (iso_sum > fm * (1.0 + isotope_budget_rtol)) {
				return std::format("sum of isotope F exceeds F_mass at Z node {}, age node {}", iZ, iA);
			}
			if (iA > 0 && diso_sum > (fm - t.mass(iZ, iA - 1)) * (1.0 + isotope_budget_rtol)) {
				return std::format("isotope returns exceed the total returned mass between age nodes {} and {} at Z node {}", iA - 1, iA, iZ);
			}
		}
	}
	return {};
}

// Device-usable, trivially copyable view of a table (pointers into device memory).
struct View {
	const double *ages = nullptr;
	const double *Z = nullptr;
	const double *F_mass = nullptr;
	const double *F_iso = nullptr;
	int nA = 0;
	int nZ = 0;
	int nIso = 0;

	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto inDomain(double age, double metallicity) const -> bool
	{
		const bool age_ok = (age >= ages[0]) && (age <= ages[nA - 1]);
		const bool z_ok = (nZ == 1) ? (metallicity == Z[0]) : ((metallicity >= Z[0]) && (metallicity <= Z[nZ - 1]));
		return age_ok && z_ok;
	}

	// Age segment index s with ages[s] <= age <= ages[s+1]; an age equal to an interior node selects the segment starting there.
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto ageSegment(double age) const -> int
	{
		int lo = 0;
		int hi = nA - 1;
		while (hi - lo > 1) {
			const int mid = (lo + hi) / 2;
			if (ages[mid] <= age) {
				lo = mid;
			} else {
				hi = mid;
			}
		}
		return lo;
	}

	// Interpolate the curve `f` (stride nA per Z node, offset to Z node 0) in age for Z node iZ.
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto ageInterp(const double *f, int iZ, int s, double age) const -> double
	{
		const double f0 = f[(iZ * nA) + s];
		const double f1 = f[(iZ * nA) + s + 1];
		const double t = (age - ages[s]) / (ages[s + 1] - ages[s]);
		const double v = f0 + (t * (f1 - f0));
		return (v > f1) ? f1 : v; // remove a one-ulp overshoot only; f1 >= f0 by validation
	}

	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto interp(const double *f, double age, double metallicity) const -> double
	{
		const int s = ageSegment(age);
		if (nZ == 1) {
			return ageInterp(f, 0, s, age);
		}
		int z0 = 0;
		while (z0 < nZ - 2 && Z[z0 + 1] <= metallicity) {
			++z0;
		}
		const double w1 = (metallicity - Z[z0]) / (Z[z0 + 1] - Z[z0]);
		const double w0 = 1.0 - w1;
		return (w0 * ageInterp(f, z0, s, age)) + (w1 * ageInterp(f, z0 + 1, s, age));
	}

	// Increment of the age-interpolated curve over (a0, a1] for Z node iZ, evaluated stably as the integral of the
	// per-segment slopes (no subtraction of two nearly equal cumulative values). Non-negative by construction for a
	// validated (monotone) table; relative rounding error of a few eps per touched segment.
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto ageIncrement(const double *f, int iZ, double a0, double a1) const -> double
	{
		if (!(a1 > a0)) {
			return 0.0;
		}
		double sum = 0.0;
		for (int s = ageSegment(a0); s < nA - 1; ++s) {
			const double lo = (a0 > ages[s]) ? a0 : ages[s];
			const double hi = (a1 < ages[s + 1]) ? a1 : ages[s + 1];
			if (hi > lo) {
				const double slope = (f[(iZ * nA) + s + 1] - f[(iZ * nA) + s]) / (ages[s + 1] - ages[s]);
				sum += slope * (hi - lo);
			}
			if (a1 <= ages[s + 1]) {
				break;
			}
		}
		return sum;
	}

	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto increment(const double *f, double a0, double a1, double metallicity) const -> double
	{
		if (nZ == 1) {
			return ageIncrement(f, 0, a0, a1);
		}
		int z0 = 0;
		while (z0 < nZ - 2 && Z[z0 + 1] <= metallicity) {
			++z0;
		}
		const double w1 = (metallicity - Z[z0]) / (Z[z0 + 1] - Z[z0]);
		const double w0 = 1.0 - w1;
		return (w0 * ageIncrement(f, z0, a0, a1)) + (w1 * ageIncrement(f, z0 + 1, a0, a1));
	}

	// Callers must check inDomain() first.
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto mass(double age, double metallicity) const -> double { return interp(F_mass, age, metallicity); }
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto massIncrement(double a0, double a1, double metallicity) const -> double
	{
		return increment(F_mass, a0, a1, metallicity);
	}
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto isoIncrement(int i, double a0, double a1, double metallicity) const -> double
	{
		return increment(F_iso + (static_cast<std::ptrdiff_t>(i) * nZ * nA), a0, a1, metallicity);
	}
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto iso(int i, double age, double metallicity) const -> double
	{
		return interp(F_iso + (static_cast<std::ptrdiff_t>(i) * nZ * nA), age, metallicity);
	}
};

// Owns device copies of a validated table.
class DeviceTable
{
      public:
	DeviceTable() = default;
	explicit DeviceTable(Table const &t) { upload(t); }

	void upload(Table const &t)
	{
		const std::string err = validate(t);
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(err.empty(), ("Invalid SSP response table: " + err).c_str());
		copy(t.ages, ages_);
		copy(t.metallicities, Z_);
		copy(t.F_mass, F_mass_);
		copy(t.F_iso, F_iso_);
		host_ = t;
	}

	[[nodiscard]] auto view() const -> View
	{
		return View{.ages = ages_.dataPtr(),
			    .Z = Z_.dataPtr(),
			    .F_mass = F_mass_.dataPtr(),
			    .F_iso = F_iso_.dataPtr(),
			    .nA = host_.nA(),
			    .nZ = host_.nZ(),
			    .nIso = host_.nIso()};
	}

	// Host view backed by the host copy (for host-side evaluation, e.g. startup consistency checks).
	[[nodiscard]] auto hostView() const -> View
	{
		return View{.ages = host_.ages.data(),
			    .Z = host_.metallicities.data(),
			    .F_mass = host_.F_mass.data(),
			    .F_iso = host_.F_iso.data(),
			    .nA = host_.nA(),
			    .nZ = host_.nZ(),
			    .nIso = host_.nIso()};
	}

	[[nodiscard]] auto table() const -> Table const & { return host_; }

      private:
	static void copy(std::vector<double> const &src, amrex::Gpu::DeviceVector<double> &dst)
	{
		dst.resize(src.size());
		if (!src.empty()) {
			amrex::Gpu::copy(amrex::Gpu::hostToDevice, src.begin(), src.end(), dst.begin());
		}
	}
	amrex::Gpu::DeviceVector<double> ages_;
	amrex::Gpu::DeviceVector<double> Z_;
	amrex::Gpu::DeviceVector<double> F_mass_;
	amrex::Gpu::DeviceVector<double> F_iso_;
	Table host_;
};

// FNV-1a hash over the model identity, isotope names and the exact bit patterns of all node values.
inline auto hash(Table const &t) -> std::uint64_t
{
	std::uint64_t h = 0xcbf29ce484222325ULL;
	const auto mix_bytes = [&h](const void *data, std::size_t n) {
		const auto *b = static_cast<const unsigned char *>(data);
		for (std::size_t k = 0; k < n; ++k) {
			h ^= b[k];
			h *= 0x100000001b3ULL;
		}
	};
	const auto mix_str = [&](std::string const &s) {
		mix_bytes(s.data(), s.size());
		const unsigned char sep = 0;
		mix_bytes(&sep, 1);
	};
	const auto mix_vec = [&](std::vector<double> const &v) {
		const std::uint64_t n = v.size();
		mix_bytes(&n, sizeof(n));
		for (double const x : v) {
			const auto bits = std::bit_cast<std::uint64_t>(x);
			mix_bytes(&bits, sizeof(bits));
		}
	};
	mix_str(t.model_id);
	mix_str(t.covers);
	for (auto const &name : t.isotopes) {
		mix_str(name);
	}
	mix_vec(t.ages);
	mix_vec(t.metallicities);
	mix_vec(t.F_mass);
	mix_vec(t.F_iso);
	if (!t.provenance.empty()) {
		mix_str(t.provenance);
	}
	return h;
}

// FNV-1a 64 of a byte string (the external file pin; detects accidental substitution, not tampering).
inline auto fnv1a64(std::string_view bytes) -> std::uint64_t
{
	std::uint64_t h = 0xcbf29ce484222325ULL;
	for (const char c : bytes) {
		h ^= static_cast<unsigned char>(c);
		h *= 0x100000001b3ULL;
	}
	return h;
}

//-------------------- External death-time response (format /1) --------------------

inline constexpr const char *external_model_name = "external_death_time_response";

namespace external
{
inline constexpr const char *format = "quokka-old-ssp-agb-death-time-response/1";
// Semantic declarations of format /1, as written by the export tool; every one must match exactly.
inline constexpr std::array<std::pair<const char *, const char *>, 7> declarations{{
    {"normalization", "per unit SSP birth mass; IMF number density normalized over the full IMF (int m xi dm = 1)"},
    {"release_model", "lifetime-integrated ejecta released at death (death-time approximation, no wind history)"},
    {"covers", "AGB channel only, initial masses in the stated domain; other channels and retained remnants are not included"},
    {"not_a_survival_fraction", "1 - F_mass is not the surviving mass fraction of the full IMF"},
    {"age_origin", "ages are SSP ages; first node a0 is the initial processed age, F(a0) = 0, deaths at or before a0 are excluded"},
    {"interval_rule", "deaths in (a1, a2]"},
    {"interpolation_contract", "linear in age between nodes (ssp_response.hpp); exact only for increments between export nodes; increments inside "
			       "a segment are approximations (refinement gives a sampled error, not a bound), and a lifetime plateau is a jump in age "
			       "that a linear interpolant cannot represent (age_jumps)"},
}};
inline constexpr const char *qualification_synthetic = "synthetic_validation_only";
inline constexpr const char *qualification_declared = "declared_complete_unverified";
inline constexpr std::size_t max_file_bytes = std::size_t{1} << 30U;
inline constexpr int max_json_depth = 64;

struct Error : std::runtime_error {
	using std::runtime_error::runtime_error;
};

inline auto lower(std::string s) -> std::string
{
	for (auto &c : s) {
		if (c >= 'A' && c <= 'Z') {
			c = static_cast<char>(c - 'A' + 'a');
		}
	}
	return s;
}

// Strict JSON syntax (RFC 8259) of the whole byte string: one top-level object, no trailing content, no NUL or other
// control byte outside JSON whitespace. yaml-cpp (a YAML parser) only extracts values from text that passed this check,
// so YAML-only forms (.nan, hex numbers, anchors, a second document, block style) are never accepted.
class JsonSyntax
{
      public:
	explicit JsonSyntax(std::string_view s) : s_(s) {}
	auto check() -> std::string
	{
		ws();
		if (i_ >= s_.size() || s_[i_] != '{') {
			fail("the document must be one JSON object");
		} else if (value(0)) {
			ws();
			if (i_ != s_.size()) {
				fail("trailing content after the JSON object");
			}
		}
		return err_;
	}

      private:
	auto fail(std::string const &what) -> bool
	{
		if (err_.empty()) {
			err_ = std::format("JSON syntax error at byte {}: {}", i_, what);
		}
		return false;
	}
	void ws()
	{
		while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) {
			++i_;
		}
	}
	[[nodiscard]] auto at(char c) const -> bool { return i_ < s_.size() && s_[i_] == c; }
	[[nodiscard]] auto digit() const -> bool { return i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9'; }
	auto string() -> bool
	{
		++i_; // opening quote
		while (i_ < s_.size()) {
			const auto c = static_cast<unsigned char>(s_[i_]);
			if (c == '"') {
				++i_;
				return true;
			}
			if (c < 0x20) {
				return fail(c == 0 ? "NUL byte" : "control character in a string");
			}
			if (c == '\\') {
				++i_;
				if (i_ >= s_.size()) {
					break;
				}
				const char e = s_[i_];
				if (e == 'u') {
					for (int k = 1; k <= 4; ++k) {
						const char h = (i_ + k < s_.size()) ? s_[i_ + k] : '\0';
						if ((h < '0' || h > '9') && (h < 'a' || h > 'f') && (h < 'A' || h > 'F')) {
							return fail("invalid \\u escape");
						}
					}
					i_ += 5;
				} else if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't') {
					++i_;
				} else {
					return fail("invalid escape");
				}
				continue;
			}
			++i_;
		}
		return fail("unterminated string");
	}
	auto number() -> bool
	{
		if (at('-')) {
			++i_;
		}
		if (at('0')) {
			++i_;
		} else if (digit()) {
			while (digit()) {
				++i_;
			}
		} else {
			return fail("invalid number");
		}
		if (at('.')) {
			++i_;
			if (!digit()) {
				return fail("invalid number");
			}
			while (digit()) {
				++i_;
			}
		}
		if (at('e') || at('E')) {
			++i_;
			if (at('+') || at('-')) {
				++i_;
			}
			if (!digit()) {
				return fail("invalid number");
			}
			while (digit()) {
				++i_;
			}
		}
		return true;
	}
	auto literal(std::string_view w) -> bool
	{
		if (s_.substr(i_, w.size()) != w) {
			return fail("invalid literal");
		}
		i_ += w.size();
		return true;
	}
	// Recursive descent over nested JSON values; the depth is bounded by max_json_depth (checked before descending), so the
	// recursion is intentional and limited.
	// NOLINTNEXTLINE(misc-no-recursion)
	auto value(int depth) -> bool
	{
		ws();
		if (i_ >= s_.size()) {
			return fail("unexpected end of input");
		}
		const char c = s_[i_];
		if (c == '{' || c == '[') {
			if (depth >= max_json_depth) {
				return fail("nesting too deep");
			}
			const char close = (c == '{') ? '}' : ']';
			++i_;
			ws();
			if (at(close)) {
				++i_;
				return true;
			}
			while (true) {
				if (c == '{') {
					ws();
					if (!at('"')) {
						return fail("expected a string key");
					}
					if (!string()) {
						return false;
					}
					ws();
					if (!at(':')) {
						return fail("expected ':'");
					}
					++i_;
				}
				if (!value(depth + 1)) {
					return false;
				}
				ws();
				if (at(',')) {
					++i_;
					continue;
				}
				if (at(close)) {
					++i_;
					return true;
				}
				return fail("expected ',' or a closing bracket");
			}
		}
		if (c == '"') {
			return string();
		}
		if (c == '-' || (c >= '0' && c <= '9')) {
			return number();
		}
		if (c == 't') {
			return literal("true");
		}
		if (c == 'f') {
			return literal("false");
		}
		if (c == 'n') {
			return literal("null");
		}
		return fail(c == '\0' ? "NUL byte" : "unexpected character");
	}
	std::string_view s_;
	std::size_t i_ = 0;
	std::string err_;
};

// Typed accessors on the parsed document (quoted scalars carry the tag "!", plain JSON numbers and literals "?").
inline auto member(YAML::Node const &map, const char *key, std::string const &where) -> YAML::Node
{
	if (!map.IsMap()) {
		throw Error(where + " must be a JSON object");
	}
	const YAML::Node v = map[key];
	if (!v.IsDefined()) {
		throw Error(std::format("{}.{} is missing", where, key));
	}
	return v;
}
inline void exactKeys(YAML::Node const &map, std::vector<std::string> const &required, std::vector<std::string> const &optional, std::string const &where)
{
	if (!map.IsMap()) {
		throw Error(where + " must be a JSON object");
	}
	for (auto const &k : required) {
		if (!map[k].IsDefined()) {
			throw Error(std::format("{}.{} is missing", where, k));
		}
	}
	for (auto it = map.begin(); it != map.end(); ++it) {
		const std::string k = it->first.Scalar();
		if (std::ranges::find(required, k) == required.end() && std::ranges::find(optional, k) == optional.end()) {
			throw Error(std::format("{} has the unexpected key \"{}\" (not part of format /1)", where, k));
		}
	}
}
inline auto str(YAML::Node const &n, std::string const &where) -> std::string
{
	if (!n.IsScalar() || n.Tag() != "!") {
		throw Error(where + " must be a JSON string");
	}
	return n.Scalar();
}
inline auto nonblank(YAML::Node const &n, std::string const &where) -> std::string
{
	std::string s = str(n, where);
	if (s.find_first_not_of(" \t\n\r") == std::string::npos) {
		throw Error(where + " must be a non-blank string");
	}
	return s;
}
/// True when the JSON number text, converted to the finite double v, denotes a value this format accepts: a normal
/// double, or a zero written as zero. A non-zero subnormal v, and a zero v obtained from text with a non-zero mantissa
/// (underflow), are not accepted. The decision uses the value and the text only, never the error state of the
/// conversion: for underflow that state depends on the C++ standard library (libc++ fails the stream extraction when
/// strtod reports ERANGE; libstdc++ returns the subnormal or zero without an error).
inline auto normalOrWrittenZero(double v, std::string_view text) -> bool
{
	if (v != 0.0) {
		return std::abs(v) >= std::numeric_limits<double>::min();
	}
	return text.substr(0, text.find_first_of("eE")).find_first_of("123456789") == std::string_view::npos;
}
inline auto num(YAML::Node const &n, std::string const &where) -> double
{
	if (!n.IsScalar() || n.Tag() != "?" || n.Scalar().empty() || (n.Scalar()[0] != '-' && (n.Scalar()[0] < '0' || n.Scalar()[0] > '9'))) {
		throw Error(where + " must be a JSON number");
	}
	double v = NAN;
	{
		// The text-to-double conversion of the C library may raise floating-point exceptions (glibc's strtod raises
		// overflow for "1e400"). With trapping enabled (amrex.fpe_trap_overflow = 1) that would end the run with SIGFPE
		// before this format's own error is reported. Traps are off for the conversion only; its result is validated
		// below from the value and the text. The guard leaves the floating-point environment as it found it, on return
		// and when the conversion throws: the trap mask is restored, and so is the state of the exception flags (flags
		// the conversion raised are discarded, flags that were already raised stay raised). The flags are restored
		// before the traps, so a flag raised by the conversion is never left pending when its trap comes back.
		struct TrapsOff {
			amrex::FPExcept previous;
			std::fexcept_t flags{};
			TrapsOff() : previous(amrex::disableFPExcept(amrex::FPExcept::all)) { static_cast<void>(std::fegetexceptflag(&flags, FE_ALL_EXCEPT)); }
			TrapsOff(TrapsOff const &) = delete;
			TrapsOff(TrapsOff &&) = delete;
			auto operator=(TrapsOff const &) -> TrapsOff & = delete;
			auto operator=(TrapsOff &&) -> TrapsOff & = delete;
			~TrapsOff()
			{
				static_cast<void>(std::fesetexceptflag(&flags, FE_ALL_EXCEPT));
				amrex::setFPExcept(previous);
			}
		};
		const TrapsOff traps_off;
		try {
			v = n.as<double>();
		} catch (YAML::Exception const &) {
			// Overflow on every standard library; underflow and subnormal results on those that fail the extraction for
			// them.
			throw Error(std::format("{} = {} is not representable as a normal finite double", where, n.Scalar()));
		}
	}
	if (!std::isfinite(v)) {
		throw Error(std::format("{} = {} is not finite", where, n.Scalar()));
	}
	if (!normalOrWrittenZero(v, n.Scalar())) {
		throw Error(std::format("{} = {} is not representable as a normal finite double", where, n.Scalar()));
	}
	return v;
}
inline auto boolean(YAML::Node const &n, std::string const &where) -> bool
{
	if (!n.IsScalar() || n.Tag() != "?" || (n.Scalar() != "true" && n.Scalar() != "false")) {
		throw Error(where + " must be true or false");
	}
	return n.Scalar() == "true";
}
inline auto seq(YAML::Node const &n, std::string const &where) -> YAML::Node
{
	if (!n.IsSequence()) {
		throw Error(where + " must be a JSON array");
	}
	return n;
}
inline auto numbers(YAML::Node const &n, std::string const &where) -> std::vector<double>
{
	std::vector<double> v;
	const YAML::Node s = seq(n, where);
	v.reserve(s.size());
	for (std::size_t k = 0; k < s.size(); ++k) {
		v.push_back(num(s[k], std::format("{}[{}]", where, k)));
	}
	return v;
}
inline auto strings(YAML::Node const &n, std::string const &where) -> std::vector<std::string>
{
	std::vector<std::string> v;
	const YAML::Node s = seq(n, where);
	v.reserve(s.size());
	for (std::size_t k = 0; k < s.size(); ++k) {
		v.push_back(str(s[k], std::format("{}[{}]", where, k)));
	}
	return v;
}
inline auto sha256(YAML::Node const &n, std::string const &where) -> std::string
{
	std::string s = str(n, where);
	const bool ok = s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
	if (!ok) {
		throw Error(std::format("{} = \"{}\" is not a lowercase hexadecimal SHA-256 digest", where, s));
	}
	return s;
}
inline auto oneOf(std::string const &v, std::vector<std::string> const &allowed, std::string const &where) -> std::string
{
	if (std::ranges::find(allowed, v) == allowed.end()) {
		std::string list;
		for (auto const &a : allowed) {
			list += (list.empty() ? "" : ", ") + a;
		}
		throw Error(std::format("{} = \"{}\" is not one of: {}", where, v, list));
	}
	return v;
}
// Length-prefixed field of the canonical provenance string (unambiguous for any value).
inline void appendField(std::string &out, std::string const &key, std::string const &value) { out += std::format("{}={}:{};", key, value.size(), value); }

} // namespace external

// Result of parsing an external response file: on success `error` is empty and `table` holds the tracked isotopes in
// tracked order (validated with validate()); the summary fields describe the whole file.
struct ExternalResponse {
	Table table;
	std::string error;
	std::string qualification;
	int file_isotopes = 0;
	double max_refinement_rel_error = NAN; // the export's sampled linear-in-age error relative to the isotope totals
	double untracked_last = NAN;	       // F_mass - sum of the tracked F_i at the last age node
};

// Parse and validate a format /1 export (the exact file bytes). The WHOLE export is validated first, untracked species
// included; only then are the tracked isotopes selected by case-insensitive name (no aliases), in tracked order.
// `acknowledged_qualification` must equal the file's physical_qualification exactly. Nothing is clipped, rescaled,
// inferred or filled with zeros.
inline auto parseExternalResponse(std::string_view bytes, std::vector<std::string> const &tracked, std::string const &acknowledged_qualification)
    -> ExternalResponse
{
	namespace ex = external;
	ExternalResponse r;
	try {
		if (const auto nul = bytes.find('\0'); nul != std::string_view::npos) {
			throw ex::Error(std::format("embedded NUL byte at offset {}", nul));
		}
		if (const std::string syntax = ex::JsonSyntax(bytes).check(); !syntax.empty()) {
			throw ex::Error(syntax);
		}
		YAML::Node loaded;
		try {
			loaded = YAML::Load(std::string(bytes));
		} catch (YAML::Exception const &e) {
			throw ex::Error(std::string("not a valid JSON document (duplicate keys are rejected): ") + e.what());
		}
		const YAML::Node d = loaded; // const access only: a lookup never inserts a key
		const std::string top = "export";
		ex::exactKeys(d,
			      {"format",
			       "physical_qualification",
			       "qualification_blockers",
			       "normalization",
			       "release_model",
			       "covers",
			       "not_a_survival_fraction",
			       "age_origin",
			       "interval_rule",
			       "interpolation_contract",
			       "age_jumps",
			       "Z",
			       "Z_provenance",
			       "agb_domain_Msun",
			       "imf",
			       "yield_table",
			       "lifetimes",
			       "code_sha256",
			       "q_mass",
			       "isotope_coverage",
			       "isotopes",
			       "ages_s",
			       "F_mass",
			       "F_iso",
			       "segment_budget",
			       "pointwise_budget",
			       "refinement"},
			      {"archive", "excluded_species", "input_metadata"}, top);

		// ---- Declared semantics of format /1 ----
		const std::string fmt = ex::str(d["format"], "format");
		if (fmt != ex::format) {
			throw ex::Error(std::format(R"(format = "{}"; only "{}" is supported)", fmt, ex::format));
		}
		for (auto const &[key, expected] : ex::declarations) {
			if (ex::str(d[key], key) != expected) {
				throw ex::Error(std::format("{} differs from the format /1 declaration \"{}\"", key, expected));
			}
		}

		// ---- Provenance (typed; recorded as declared, not verified) ----
		const YAML::Node imf = d["imf"];
		ex::exactKeys(imf, {"m_min", "m_max", "m_break", "m_peak", "sigma_log10", "alpha"}, {}, "imf");
		const double m_min = ex::num(imf["m_min"], "imf.m_min");
		const double m_max = ex::num(imf["m_max"], "imf.m_max");
		const double m_break = ex::num(imf["m_break"], "imf.m_break");
		const double m_peak = ex::num(imf["m_peak"], "imf.m_peak");
		const double sigma = ex::num(imf["sigma_log10"], "imf.sigma_log10");
		const double alpha = ex::num(imf["alpha"], "imf.alpha");
		if (m_min <= 0.0 || m_min >= m_break || m_break >= m_max || m_peak <= 0.0 || sigma <= 0.0 || alpha <= 0.0) {
			throw ex::Error("imf: need 0 < m_min < m_break < m_max and positive m_peak, sigma_log10 and alpha");
		}
		const std::vector<double> dom = ex::numbers(d["agb_domain_Msun"], "agb_domain_Msun");
		if (dom.size() != 2 || dom[0] <= 0.0 || dom[0] >= dom[1]) {
			throw ex::Error("agb_domain_Msun must be [m_lo, m_hi] with 0 < m_lo < m_hi");
		}
		if (dom[0] < m_min || dom[1] > m_max) {
			throw ex::Error(
			    std::format("agb_domain_Msun [{}, {}] lies outside the declared full IMF range [{}, {}]", dom[0], dom[1], m_min, m_max));
		}
		const YAML::Node yt = d["yield_table"];
		ex::exactKeys(yt, {"source", "sha256", "status", "coordinate", "notes"}, {}, "yield_table");
		ex::nonblank(yt["source"], "yield_table.source");
		ex::sha256(yt["sha256"], "yield_table.sha256");
		const std::string y_status =
		    ex::oneOf(ex::str(yt["status"], "yield_table.status"), {"reproduced", "unresolved", "synthetic"}, "yield_table.status");
		ex::oneOf(ex::str(yt["coordinate"], "yield_table.coordinate"), {"ln", "linear"}, "yield_table.coordinate");
		ex::strings(yt["notes"], "yield_table.notes");
		const YAML::Node lt = d["lifetimes"];
		ex::exactKeys(lt, {"source", "sha256", "pairing", "notes", "z_dependent", "domain_Msun"}, {}, "lifetimes");
		ex::nonblank(lt["source"], "lifetimes.source");
		ex::sha256(lt["sha256"], "lifetimes.sha256");
		const std::string l_pairing =
		    ex::oneOf(ex::str(lt["pairing"], "lifetimes.pairing"), {"matched", "unresolved", "synthetic"}, "lifetimes.pairing");
		ex::strings(lt["notes"], "lifetimes.notes");
		ex::boolean(lt["z_dependent"], "lifetimes.z_dependent");
		const std::vector<double> ldom = ex::numbers(lt["domain_Msun"], "lifetimes.domain_Msun");
		if (ldom.size() != 2 || ldom[0] > dom[0] || dom[1] > ldom[1]) {
			throw ex::Error("lifetimes.domain_Msun must be [lo, hi] containing agb_domain_Msun");
		}
		const YAML::Node qm = d["q_mass"];
		if (qm.IsNull()) {
			throw ex::Error("q_mass is null: the export has no independently documented returned-mass budget (Q_mass); an isotope-only response "
					"is not a returned-gas budget and is never derived from isotope sums");
		}
		ex::exactKeys(qm, {"source", "sha256", "status"}, {}, "q_mass");
		ex::nonblank(qm["source"], "q_mass.source");
		ex::sha256(qm["sha256"], "q_mass.sha256");
		const std::string q_status = ex::oneOf(ex::str(qm["status"], "q_mass.status"), {"documented", "synthetic"}, "q_mass.status");
		const YAML::Node code = d["code_sha256"];
		if (!code.IsMap() || code.size() == 0) {
			throw ex::Error("code_sha256 must be a non-empty JSON object");
		}
		for (auto it = code.begin(); it != code.end(); ++it) {
			ex::sha256(it->second, "code_sha256." + it->first.Scalar());
		}
		const std::string z_prov = ex::nonblank(d["Z_provenance"], "Z_provenance");
		ex::oneOf(ex::str(d["isotope_coverage"], "isotope_coverage"), {"complete", "subset"}, "isotope_coverage");
		if (d["archive"].IsDefined()) {
			const YAML::Node a = d["archive"];
			ex::exactKeys(a, {"archive", "archive_sha256", "member", "member_sha256"}, {}, "archive");
			ex::nonblank(a["archive"], "archive.archive");
			ex::sha256(a["archive_sha256"], "archive.archive_sha256");
			ex::nonblank(a["member"], "archive.member");
			ex::sha256(a["member_sha256"], "archive.member_sha256");
		}
		if (d["input_metadata"].IsDefined()) {
			const YAML::Node m = d["input_metadata"];
			ex::exactKeys(m, {"file", "sha256", "content"}, {}, "input_metadata");
			ex::nonblank(m["file"], "input_metadata.file");
			ex::sha256(m["sha256"], "input_metadata.sha256");
			if (!m["content"].IsMap()) {
				throw ex::Error("input_metadata.content must be a JSON object");
			}
		}

		// ---- Qualification: the exporting tool's label, consistent with the declared statuses; exact acknowledgement ----
		const std::string q = ex::str(d["physical_qualification"], "physical_qualification");
		const std::vector<std::string> blockers = ex::strings(d["qualification_blockers"], "qualification_blockers");
		if (q == "blocked") {
			throw ex::Error("physical_qualification = \"blocked\": the exporting tool marked this response unusable (" +
					(blockers.empty() ? std::string("no reason given") : blockers.front()) + ")");
		}
		ex::oneOf(q, {ex::qualification_synthetic, ex::qualification_declared}, "physical_qualification");
		if (blockers.empty()) {
			throw ex::Error("qualification_blockers must state the limitations of the qualification label");
		}
		const bool any_synthetic = y_status == "synthetic" || l_pairing == "synthetic" || q_status == "synthetic";
		const bool overlaps_8_9 = dom[1] > 8.0 && dom[0] < 9.0;
		const bool declared_ok = y_status == "reproduced" && l_pairing == "matched" && q_status == "documented" && !overlaps_8_9;
		if ((q == ex::qualification_synthetic) != any_synthetic || (q == ex::qualification_declared && !declared_ok)) {
			throw ex::Error(
			    std::format("physical_qualification = \"{}\" is inconsistent with the declared statuses (yield {}, lifetimes {}, Q_mass {}, "
					"domain [{}, {}] Msun)",
					q, y_status, l_pairing, q_status, dom[0], dom[1]));
		}
		if (acknowledged_qualification != q) {
			throw ex::Error(std::format("the file's physical_qualification is \"{}\", but \"{}\" was acknowledged; the acknowledgement must "
						    "repeat the label exactly",
						    q, acknowledged_qualification));
		}
		r.qualification = q;
		if (ex::seq(d["age_jumps"], "age_jumps").size() != 0) {
			throw ex::Error(
			    "age_jumps is not empty: a lifetime plateau makes F jump at one age, which the linear-in-age runtime interpolant cannot "
			    "represent");
		}

		// ---- Numeric nodes of the whole export ----
		const double Z = ex::num(d["Z"], "Z");
		if (Z < 0.0 || Z >= 1.0) {
			throw ex::Error(std::format("Z = {} must lie in [0, 1)", Z));
		}
		const std::vector<double> ages = ex::numbers(d["ages_s"], "ages_s");
		const auto nA = ages.size();
		if (nA < 2) {
			throw ex::Error("ages_s needs at least two nodes");
		}
		for (std::size_t k = 0; k < nA; ++k) {
			if (!(ages[k] >= 0.0) || (k > 0 && !(ages[k] > ages[k - 1]))) {
				throw ex::Error(std::format("ages_s must be non-negative and strictly increasing (node {})", k));
			}
		}
		if (d["F_mass"].IsNull()) {
			throw ex::Error("F_mass is null: the export has no returned-mass response (no Q_mass); an isotope-only response is not a returned-gas "
					"budget and is never derived from isotope sums");
		}
		const std::vector<double> F_mass = ex::numbers(d["F_mass"], "F_mass");
		const std::vector<std::string> names = ex::strings(d["isotopes"], "isotopes");
		const YAML::Node fiso = ex::seq(d["F_iso"], "F_iso");
		if (F_mass.size() != nA || fiso.size() != names.size() || names.empty()) {
			throw ex::Error(std::format("shape mismatch: {} ages, {} F_mass values, {} isotope names, {} F_iso rows", nA, F_mass.size(),
						    names.size(), fiso.size()));
		}
		std::vector<std::vector<double>> F;
		for (std::size_t i = 0; i < names.size(); ++i) {
			if (names[i].empty()) {
				throw ex::Error(std::format("isotopes[{}] is empty", i));
			}
			for (std::size_t j = 0; j < i; ++j) {
				if (ex::lower(names[j]) == ex::lower(names[i])) {
					throw ex::Error(std::format(R"(isotope names "{}" and "{}" are the same up to case (ambiguous))", names[j], names[i]));
				}
			}
			F.push_back(ex::numbers(fiso[i], "F_iso[" + names[i] + "]"));
			if (F.back().size() != nA) {
				throw ex::Error(std::format("F_iso[{}] has {} values, expected {}", names[i], F.back().size(), nA));
			}
		}
		// Every curve (mass and every isotope, tracked or not): F(a0) = 0, non-negative, non-decreasing; F_mass <= 1.
		const auto curve = [&](std::vector<double> const &f, std::string const &name) {
			if (f[0] != 0.0) {
				throw ex::Error(std::format("{} at the first age node is {} (age_origin requires F(a0) = 0)", name, f[0]));
			}
			for (std::size_t k = 0; k < nA; ++k) {
				if (!(f[k] >= 0.0)) {
					throw ex::Error(
					    std::format("{} is negative at age node {} ({}): format /1 holds total ejecta; net yields must be converted "
							"offline (nothing is clipped)",
							name, k, f[k]));
				}
				if (k > 0 && f[k] < f[k - 1]) {
					throw ex::Error(std::format("{} decreases between age nodes {} and {} (negative return)", name, k - 1, k));
				}
			}
		};
		curve(F_mass, "F_mass");
		for (std::size_t i = 0; i < names.size(); ++i) {
			curve(F[i], "F_" + names[i]);
		}
		if (F_mass[nA - 1] > 1.0) {
			throw ex::Error(std::format("F_mass = {} exceeds 1 (more than the birth mass)", F_mass[nA - 1]));
		}
		// Node and segment budgets over ALL species: sum_i F_i <= F_mass and sum_i dF_i <= dF_mass (relative 1e-12). Every
		// species is first bounded by the (finite, <= 1) returned mass, so the sums are finite; the rounding allowance
		// 8 eps F_mass is derived from that validated bound (sums of a legitimate table, and differences of its
		// accumulated nodes, carry at most about eps of the bounded sum), never from the sum being checked.
		constexpr double eps = std::numeric_limits<double>::epsilon();
		for (std::size_t k = 0; k < nA; ++k) {
			const double slack = 8.0 * eps * F_mass[k];
			const double node_limit = (F_mass[k] * (1.0 + isotope_budget_rtol)) + slack;
			double s = 0.0;
			double ds = 0.0;
			for (std::size_t i = 0; i < names.size(); ++i) {
				if (F[i][k] > node_limit) {
					throw ex::Error(
					    std::format("F_{} ({}) exceeds F_mass ({}) at age node {}: one species cannot return more than the returned mass",
							names[i], F[i][k], F_mass[k], k));
				}
				s += F[i][k];
				ds += (k > 0) ? (F[i][k] - F[i][k - 1]) : 0.0;
			}
			if (!(std::isfinite(s) && std::isfinite(ds))) {
				throw ex::Error(std::format("the isotope sums at age node {} are not finite", k));
			}
			if (s > node_limit) {
				throw ex::Error(std::format("sum of all isotope F ({}) exceeds F_mass ({}) at age node {}", s, F_mass[k], k));
			}
			if (k > 0 && ds > ((F_mass[k] - F_mass[k - 1]) * (1.0 + isotope_budget_rtol)) + slack) {
				throw ex::Error(std::format("isotope returns ({}) exceed the returned mass ({}) between age nodes {} and {}", ds,
							    F_mass[k] - F_mass[k - 1], k - 1, k));
			}
		}
		// Recorded budgets of the export: one entry per segment on the same nodes, each ok; exact pointwise check ok.
		const YAML::Node segs = ex::seq(d["segment_budget"], "segment_budget");
		if (segs.size() != nA - 1) {
			throw ex::Error(std::format("segment_budget has {} entries, expected {}", segs.size(), nA - 1));
		}
		for (std::size_t k = 0; k + 1 < nA; ++k) {
			const std::string w = std::format("segment_budget[{}]", k);
			ex::exactKeys(segs[k], {"age_s", "sum_dF_iso", "dF_mass", "ok"}, {}, w);
			const std::vector<double> sa = ex::numbers(segs[k]["age_s"], w + ".age_s");
			ex::num(segs[k]["sum_dF_iso"], w + ".sum_dF_iso");
			ex::num(segs[k]["dF_mass"], w + ".dF_mass");
			if (sa.size() != 2 || sa[0] != ages[k] || sa[1] != ages[k + 1] || !ex::boolean(segs[k]["ok"], w + ".ok")) {
				throw ex::Error(w + " does not record a passed budget on the export's own age nodes");
			}
		}
		const YAML::Node pb = d["pointwise_budget"];
		ex::exactKeys(pb, {"min_margin_Msun", "at_m_Msun", "Q_mass_there", "sum_Q_iso_there", "ok", "method"}, {}, "pointwise_budget");
		for (const char *k : {"min_margin_Msun", "at_m_Msun", "Q_mass_there", "sum_Q_iso_there"}) {
			ex::num(pb[k], std::string("pointwise_budget.") + k);
		}
		ex::nonblank(pb["method"], "pointwise_budget.method");
		if (!ex::boolean(pb["ok"], "pointwise_budget.ok")) {
			throw ex::Error("pointwise_budget.ok is false: sum_i Q_i(m) exceeds Q_mass(m) somewhere in the domain");
		}
		const YAML::Node rf = d["refinement"];
		ex::exactKeys(rf, {"kind", "probes_per_segment", "max_abs_error_F_iso", "max_error_F_iso_relative_to_isotope_total", "max_abs_error_F_mass"},
			      {}, "refinement");
		ex::nonblank(rf["kind"], "refinement.kind");
		ex::num(rf["probes_per_segment"], "refinement.probes_per_segment");
		ex::num(rf["max_abs_error_F_iso"], "refinement.max_abs_error_F_iso");
		ex::num(rf["max_abs_error_F_mass"], "refinement.max_abs_error_F_mass");
		r.max_refinement_rel_error = ex::num(rf["max_error_F_iso_relative_to_isotope_total"], "refinement.max_error_F_iso_relative_to_isotope_total");

		// ---- Excluded species (optional): unambiguous names, disjoint from the exported isotopes ----
		std::vector<std::string> excluded;
		std::string excluded_reason = "no reason given";
		if (d["excluded_species"].IsDefined()) {
			const YAML::Node es = d["excluded_species"];
			ex::exactKeys(es, {"file", "sha256", "species", "reason"}, {}, "excluded_species");
			ex::nonblank(es["file"], "excluded_species.file");
			ex::sha256(es["sha256"], "excluded_species.sha256");
			excluded = ex::strings(es["species"], "excluded_species.species");
			if (!es["reason"].IsNull()) {
				excluded_reason = ex::str(es["reason"], "excluded_species.reason");
			}
			for (std::size_t i = 0; i < excluded.size(); ++i) {
				for (std::size_t j = 0; j < i; ++j) {
					if (ex::lower(excluded[j]) == ex::lower(excluded[i])) {
						throw ex::Error(std::format(R"(excluded species "{}" and "{}" are the same up to case (ambiguous))",
									    excluded[j], excluded[i]));
					}
				}
				for (auto const &n : names) {
					if (ex::lower(n) == ex::lower(excluded[i])) {
						throw ex::Error(std::format("\"{}\" is both an exported isotope and an excluded species (ambiguous)", n));
					}
				}
			}
		}

		// ---- Projection onto the tracked isotopes (tracked order; case-insensitive, no aliases) ----
		Table t;
		t.model_id = external_model_name;
		t.covers = ex::str(d["covers"], "covers");
		t.ages = ages;
		t.metallicities = {Z};
		t.F_mass = F_mass;
		std::vector<std::string> missing;
		double tracked_last = 0.0;
		for (std::size_t j = 0; j < tracked.size(); ++j) {
			const std::string want = ex::lower(tracked[j]);
			for (std::size_t k = 0; k < j; ++k) {
				if (ex::lower(tracked[k]) == want) {
					throw ex::Error(
					    std::format(R"(tracked isotopes "{}" and "{}" are the same up to case (ambiguous))", tracked[k], tracked[j]));
				}
			}
			for (auto const &e : excluded) {
				if (ex::lower(e) == want) {
					throw ex::Error(std::format("tracked isotope {} is excluded by the export ({})", tracked[j], excluded_reason));
				}
			}
			std::size_t found = names.size();
			for (std::size_t i = 0; i < names.size(); ++i) {
				if (ex::lower(names[i]) == want) {
					found = i;
				}
			}
			if (found == names.size()) {
				missing.push_back(tracked[j]);
				continue;
			}
			t.isotopes.push_back(tracked[j]);
			t.F_iso.insert(t.F_iso.end(), F[found].begin(), F[found].end());
			tracked_last += F[found][nA - 1];
		}
		if (!missing.empty()) {
			std::string list;
			for (auto const &m : missing) {
				list += (list.empty() ? "" : ", ") + m;
			}
			throw ex::Error("tracked isotope(s) absent from the export (never filled with zeros): " + list);
		}
		std::string prov;
		ex::appendField(prov, "model", external_model_name);
		ex::appendField(prov, "format", ex::format);
		ex::appendField(prov, "file_fnv1a64", std::to_string(fnv1a64(bytes)));
		ex::appendField(prov, "physical_qualification", q);
		ex::appendField(prov, "Z", std::format("{:a}", Z));
		ex::appendField(prov, "Z_provenance", z_prov);
		t.provenance = prov;
		if (const std::string err = validate(t); !err.empty()) {
			throw ex::Error("projected table: " + err);
		}
		r.table = std::move(t);
		r.file_isotopes = static_cast<int>(names.size());
		r.untracked_last = F_mass[nA - 1] - tracked_last;
	} catch (external::Error const &e) {
		r.error = e.what();
	} catch (YAML::Exception const &e) {
		r.error = std::string("unexpected document structure: ") + e.what();
	}
	return r;
}

// Collective: true iff `s` equals the I/O rank's value on every rank.
inline auto sameOnAllRanks(std::string const &s) -> bool
{
	const int root = amrex::ParallelDescriptor::IOProcessorNumber();
	auto n = static_cast<amrex::Long>(s.size());
	amrex::ParallelDescriptor::Bcast(&n, 1, root);
	std::string r = s;
	r.resize(static_cast<std::size_t>(n));
	if (n > 0) {
		amrex::ParallelDescriptor::Bcast(r.data(), static_cast<std::size_t>(n), root);
	}
	int differs = (r != s) ? 1 : 0;
	amrex::ParallelDescriptor::ReduceIntMax(differs);
	return differs == 0;
}

// Collective: read the exact bytes of `path` on the I/O rank only (binary, completion checked) and broadcast them.
// Returns an error (identical on every rank) instead of the bytes on failure; no NUL terminator is appended.
inline auto readAndBroadcastBytes(std::string const &path, std::string &bytes) -> std::string
{
	const int root = amrex::ParallelDescriptor::IOProcessorNumber();
	int status = 0;
	amrex::Long n = 0;
	bytes.clear();
	if (amrex::ParallelDescriptor::IOProcessor()) {
		std::ifstream in(path, std::ios::binary);
		if (!in) {
			status = 1;
		} else {
			in.seekg(0, std::ios::end);
			const std::streamoff size = in.tellg();
			in.seekg(0, std::ios::beg);
			if (size < 0) {
				status = 2;
			} else if (std::cmp_greater(size, external::max_file_bytes)) {
				status = 3;
			} else {
				bytes.resize(static_cast<std::size_t>(size));
				in.read(bytes.data(), size);
				if (in.gcount() != size || in.peek() != std::ifstream::traits_type::eof()) {
					status = 2;
				}
				n = static_cast<amrex::Long>(size);
			}
		}
	}
	amrex::ParallelDescriptor::Bcast(&status, 1, root);
	if (status != 0) {
		bytes.clear();
		std::string_view reason = "could not be read completely";
		if (status == 1) {
			reason = "cannot be opened";
		} else if (status == 3) {
			reason = "exceeds the 1 GiB size limit";
		}
		return std::format("\"{}\" {} on the I/O rank", path, reason);
	}
	amrex::ParallelDescriptor::Bcast(&n, 1, root);
	bytes.resize(static_cast<std::size_t>(n));
	if (n > 0) {
		amrex::ParallelDescriptor::Bcast(bytes.data(), static_cast<std::size_t>(n), root);
	}
	return {};
}

// Strict unsigned decimal (1-20 digits, no sign or whitespace, at most 2^64 - 1). Returns false if malformed.
inline auto parseUnsignedDecimal(std::string const &s, std::uint64_t &v) -> bool
{
	if (s.empty() || s.size() > 20 || s.find_first_not_of("0123456789") != std::string::npos) {
		return false;
	}
	v = 0;
	for (const char c : s) {
		const auto d = static_cast<std::uint64_t>(c - '0');
		if (v > (std::numeric_limits<std::uint64_t>::max() - d) / 10) {
			return false;
		}
		v = (v * 10) + d;
	}
	return true;
}

// Build the external model named by `<prefix>.model = external_death_time_response` (see buildModelFromParmParse()).
// Inputs (all required): <prefix>.external.file, <prefix>.external.file_fnv1a64 (unsigned decimal FNV-1a 64 of the
// file bytes) and <prefix>.external.acknowledge_qualification (the file's physical_qualification, repeated exactly).
// Collective; every failure aborts identically on all ranks.
inline auto buildExternalModel(std::string const &prefix, std::vector<std::string> const &tracked_isotopes) -> Table
{
	const amrex::ParmParse pe(prefix + ".external");
	std::string file;
	std::string pin_text;
	std::string ack;
	pe.query("file", file);
	pe.query("file_fnv1a64", pin_text);
	pe.query("acknowledge_qualification", ack);
	std::string inputs;
	external::appendField(inputs, "file", file);
	external::appendField(inputs, "file_fnv1a64", pin_text);
	external::appendField(inputs, "acknowledge_qualification", ack);
	for (auto const &name : tracked_isotopes) {
		external::appendField(inputs, "tracked", name);
	}
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sameOnAllRanks(inputs),
					 ("External SSP response: " + prefix + ".external.* inputs or the tracked isotopes differ across MPI ranks.").c_str());
	if (file.empty() || pin_text.empty() || ack.empty()) {
		amrex::Abort(prefix + ".model = " + external_model_name + " requires " + prefix + ".external.file, " + prefix + ".external.file_fnv1a64 and " +
			     prefix + ".external.acknowledge_qualification.");
	}
	std::uint64_t pin = 0;
	if (!parseUnsignedDecimal(pin_text, pin)) {
		amrex::Abort(std::format("{}.external.file_fnv1a64 must be the unsigned decimal FNV-1a 64 of the file bytes (1-20 digits), got \"{}\".", prefix,
					 pin_text));
	}
	std::string bytes;
	if (const std::string err = readAndBroadcastBytes(file, bytes); !err.empty()) {
		amrex::Abort("External SSP response: " + err + ".");
	}
	const std::uint64_t actual = fnv1a64(bytes);
	if (actual != pin) {
		amrex::Abort(std::format("External SSP response pin mismatch: {}.external.file_fnv1a64 = {} but the bytes of \"{}\" have FNV-1a 64 = {} (wrong "
					 "or modified file; the pin is not cryptographic).",
					 prefix, pin, file, actual));
	}
	ExternalResponse r = parseExternalResponse(bytes, tracked_isotopes, ack);
	if (!r.error.empty()) {
		amrex::Abort(std::format("Invalid external SSP response \"{}\": {}.", file, r.error));
	}
	Table const &t = r.table;
	amrex::Print() << std::format("[ssp_response] external death-time response \"{}\" ({} bytes, FNV-1a 64 {}): Z = {}, ages {:.6g}-{:.6g} Myr ({} "
				      "nodes), {} of {} isotopes tracked, F_mass(a_last) = {:.6e} of which {:.6e} untracked; physical_qualification "
				      "= {} (the exporting tool's label, acknowledged; not a physical certification); sampled linear-in-age error {:.3e} "
				      "of the isotope totals (not a bound)\n",
				      file, bytes.size(), actual, t.metallicities[0], t.ages.front() / 3.15576e13, t.ages.back() / 3.15576e13, t.nA(), t.nIso(),
				      r.file_isotopes, t.F_mass.back(), r.untracked_last, r.qualification, r.max_refinement_rel_error);
	return r.table;
}

// Build the response model named by `<prefix>.model`. Two models exist, each requested explicitly: the synthetic
// piecewise-linear validation model (with `<prefix>.allow_synthetic_validation_model = 1`) and an external format /1
// death-time response file (`external_death_time_response`, buildExternalModel()). Any other request (including an
// absent model) aborts, because no production SSP response has been selected.
//
// Synthetic model inputs (all required):
//   <prefix>.synthetic.ages_Gyr      age nodes [Gyr] (converted with 1 Gyr = 3.15576e16 s)
//   <prefix>.synthetic.metallicities Z nodes
//   <prefix>.synthetic.F_mass        nZ * nA values, Z-major: F_mass[iZ * nA + iA]
//   <prefix>.synthetic.isotopes      isotope names; must equal `tracked_isotopes` in order
//   <prefix>.synthetic.F_<isotope>   nZ * nA values per isotope, same ordering (zero values allowed and must be explicit)
//   <prefix>.synthetic.covers        description of the mass-loss processes included in F_mass
//
// `mass_only` (the tracer adapter of the continuous return, <prefix>.mode = "tracer"): only F_mass is used and no isotope is
// tracked, so `tracked_isotopes` must be empty. The synthetic model then takes NO isotope input at all (a list or an
// F_<isotope> table, including a zero one, is an error: a mass-only validation table is declared as such, never dressed
// up as an isotope table). An external format /1 file is read and validated exactly as before, with every species curve
// it really contains; none of them is selected.
inline auto buildModelFromParmParse(std::string const &prefix, std::vector<std::string> const &tracked_isotopes, bool mass_only = false) -> Table
{
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!mass_only || tracked_isotopes.empty(), "ssp_response: a mass-only response tracks no isotopes.");
	const amrex::ParmParse pp(prefix);
	std::string model;
	pp.query("model", model);
	// Before any model-specific branch or collective (callers may reach this without the population entry check).
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sameOnAllRanks(model), (prefix + ".model differs across MPI ranks.").c_str());
	if (model.empty()) {
		amrex::Abort(prefix +
			     ".model is not set. No production SSP return response has been selected; only the explicitly requested "
			     "synthetic validation model \"" +
			     std::string(synthetic_model_name) + "\" and an explicitly pinned external response file \"" + std::string(external_model_name) +
			     "\" are implemented.");
	}
	if (model == external_model_name) {
		return buildExternalModel(prefix, tracked_isotopes);
	}
	if (model != synthetic_model_name) {
		amrex::Abort(prefix + ".model = \"" + model +
			     "\" is not available. No production SSP return response has been selected; only the "
			     "synthetic validation model \"" +
			     std::string(synthetic_model_name) + "\" and an explicitly pinned external response file \"" + std::string(external_model_name) +
			     "\" are implemented.");
	}
	int allow = 0;
	pp.query("allow_synthetic_validation_model", allow);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(allow == 1, "The synthetic SSP response is a numerical validation model, not a stellar-evolution model. Set "
						     "allow_synthetic_validation_model = 1 to use it explicitly.");

	const amrex::ParmParse ps(prefix + ".synthetic");
	Table t;
	t.model_id = synthetic_model_name;
	amrex::Vector<double> ages_Gyr;
	amrex::Vector<double> Zs;
	amrex::Vector<double> F_mass;
	amrex::Vector<std::string> isotopes;
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ps.queryarr("ages_Gyr", ages_Gyr) != 0, "synthetic SSP response: ages_Gyr is required.");
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ps.queryarr("metallicities", Zs) != 0, "synthetic SSP response: metallicities is required.");
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ps.queryarr("F_mass", F_mass) != 0, "synthetic SSP response: F_mass is required.");
	if (mass_only) {
		bool isotope_input = ps.contains("isotopes");
		for (auto const &e : amrex::ParmParse::getEntries(prefix + ".synthetic")) {
			isotope_input = isotope_input || (e.starts_with(prefix + ".synthetic.F_") && e != prefix + ".synthetic.F_mass");
		}
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!isotope_input,
						 "synthetic SSP response: the mass-only (tracer) model takes no isotope list and no F_<isotope> "
						 "table; the tracer is the total returned gas mass, not an element.");
	} else {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ps.queryarr("isotopes", isotopes) != 0, "synthetic SSP response: isotopes is required.");
	}
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ps.query("covers", t.covers) != 0 && !t.covers.empty(),
					 "synthetic SSP response: covers (the mass-loss processes included in F_mass) is required.");
	constexpr double Gyr_in_s = 3.15576e16;
	for (double const a : ages_Gyr) {
		t.ages.push_back(a * Gyr_in_s);
	}
	t.metallicities.assign(Zs.begin(), Zs.end());
	t.F_mass.assign(F_mass.begin(), F_mass.end());
	t.isotopes.assign(isotopes.begin(), isotopes.end());

	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(t.isotopes == tracked_isotopes,
					 "synthetic SSP response: isotopes must list exactly the tracked isotopes (particles.chemical_tracked_isotopes), in "
					 "order. Every tracked isotope needs an explicit table; a zero yield must be given as zeros.");
	for (auto const &name : t.isotopes) {
		amrex::Vector<double> f;
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ps.queryarr("F_" + name, f) != 0, ("synthetic SSP response: F_" + name + " is required.").c_str());
		t.F_iso.insert(t.F_iso.end(), f.begin(), f.end());
	}
	const std::string err = validate(t);
	if (!err.empty()) {
		amrex::Abort("Invalid synthetic SSP response: " + err);
	}
	return t;
}

} // namespace quokka::ssp_response

#endif // SSP_RESPONSE_HPP_
