// SPDX-License-Identifier: MIT
#ifndef PRESCRIBED_EVENT_LIST_HPP_
#define PRESCRIBED_EVENT_LIST_HPP_

/// \file prescribed_event_list.hpp
/// \brief A manual SNIa or NSM event list for the fixed old sources. Validation input only: no rate is implied.
///
/// Each plan reads one of the prefixes old_snia and old_nsm, selected by <prefix>.enabled = 1, with
///   model = "prescribed_event_list", allow_prescribed_validation_events = 1, label (non-empty), tracer_scalar (>= 0),
///   units.time (s, yr, Myr), units.length (cm, pc), units.mass (g, Msun), units.energy (erg), units.velocity (cm/s, km/s),
///   n_events (>= 0) and, for n_events > 0, the arrays events.{event_id, source_id, time, x, y, z, ejecta_mass,
///   thermal_energy, vx, vy, vz} of that length.
/// source_id is the 0-based catalogue row of the parent. time > 0 is relative to the start of the run. The velocity is the
/// bulk velocity of the ejecta. The keys of a disabled list are not read. Any other key under either prefix is rejected,
/// so a rate model is never silently ignored.
/// Events are ordered by (time, event_id). Templates, layout, spatial range, cursors and MPI agreement belong to the caller.

#include "AMReX_ParmParse.H"
#include "util/fundamental_constants.hpp"
#include "util/time_units.hpp"
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace quokka::fixed_disk
{
/// One event in CGS. id and source are integer-valued; time is relative to the start of the run.
struct ManualEvent {
	double id, source, time, x, y, z, mass, thermal, vx, vy, vz;
};

/// channel is "old_snia", "old_nsm", or empty when the selected list is off. identity holds the sorted raw input, units and policy.
struct EventList {
	std::string channel;
	int tracer = -1;
	std::vector<ManualEvent> events;
	std::string identity;
};

namespace detail
{
inline constexpr auto event_list_schema = "fixed-event-list-v1";
inline constexpr auto event_model = "prescribed_event_list";
inline constexpr std::array<std::string_view, 11> event_keys{
    "enabled",	      "model",	 "allow_prescribed_validation_events", "label", "tracer_scalar", "units.time", "units.length", "units.mass", "units.energy",
    "units.velocity", "n_events"};
inline constexpr std::array<std::string_view, 11> event_columns{"event_id",    "source_id",	 "time", "x",  "y", "z",
								"ejecta_mass", "thermal_energy", "vx",	 "vy", "vz"};
inline constexpr std::array<std::string_view, 5> unit_kinds{"time", "length", "mass", "energy", "velocity"};

struct EventUnit {
	std::string_view kind, name;
	double cgs; // at least 1
};
inline constexpr std::array<EventUnit, 10> event_units{{{.kind = "time", .name = "s", .cgs = 1.},
							{.kind = "time", .name = "yr", .cgs = quokka::yr_in_s},
							{.kind = "time", .name = "Myr", .cgs = quokka::Myr_in_s},
							{.kind = "length", .name = "cm", .cgs = 1.},
							{.kind = "length", .name = "pc", .cgs = C::parsec},
							{.kind = "mass", .name = "g", .cgs = 1.},
							{.kind = "mass", .name = "Msun", .cgs = C::M_solar},
							{.kind = "energy", .name = "erg", .cgs = 1.},
							{.kind = "velocity", .name = "cm/s", .cgs = 1.},
							{.kind = "velocity", .name = "km/s", .cgs = 1.e5}}};

// a * b for finite a and b, without an overflow trap: false if the product would not be finite.
inline auto finiteProduct(double a, double b, double &out) -> bool
{
	if (std::abs(b) > 1. && std::abs(a) > std::numeric_limits<double>::max() / std::abs(b)) {
		return false;
	}
	out = a * b;
	return true;
}

// a + b for finite non-negative a and b, without an overflow trap.
inline auto finiteSum(double a, double b, double &out) -> bool
{
	if (a > std::numeric_limits<double>::max() - b) {
		return false;
	}
	out = a + b;
	return true;
}

// First entry under prefix p that is not a key of the event list, or empty.
inline auto foreignKey(std::string const &p) -> std::string
{
	for (auto const &name : amrex::ParmParse::getEntries(p)) {
		const auto key = std::string_view(name).substr(p.size() + 1);
		const bool column = key.starts_with("events.") && std::ranges::find(event_columns, key.substr(7)) != event_columns.end();
		if (!column && std::ranges::find(event_keys, key) == event_keys.end()) {
			return name;
		}
	}
	return {};
}

// The list under prefix p, which is enabled. On success `out` holds it; otherwise `out` is untouched.
inline auto readChannel(std::string const &p, std::size_t sources, EventList &out) -> std::string
{
	const amrex::ParmParse pp(p);
	std::string model;
	int allow = 0;
	std::string label;
	int tracer = -1;
	pp.query("model", model);
	if (model != event_model) {
		return std::format(R"({}.model = "{}": only the explicit list "{}" is supported)", p, model, event_model);
	}
	pp.query("allow_prescribed_validation_events", allow);
	if (allow != 1 || pp.query("label", label) == 0 || label.empty() || pp.query("tracer_scalar", tracer) == 0 || tracer < 0) {
		return std::format("{} needs allow_prescribed_validation_events = 1, a non-empty label and tracer_scalar >= 0", p);
	}
	YAML::Node identity;
	identity["schema"] = event_list_schema;
	identity["channel"] = p;
	identity["model"] = event_model;
	identity["allow_prescribed_validation_events"] = allow;
	identity["label"] = label;
	identity["tracer_scalar"] = tracer;
	identity["order"] = "time, event_id";
	std::array<double, 5> factor{};
	const amrex::ParmParse pu(p + ".units");
	for (std::size_t k = 0; k < unit_kinds.size(); ++k) {
		std::string name;
		pu.query(unit_kinds[k], name);
		for (auto const &u : event_units) {
			if (u.kind == unit_kinds[k] && u.name == name) {
				factor[k] = u.cgs;
			}
		}
		if (factor[k] == 0.) {
			return std::format("{}.units.{} = \"{}\" is not supported", p, unit_kinds[k], name);
		}
		identity["units"][std::string(unit_kinds[k])] = name;
	}
	int n = -1;
	if (pp.query("n_events", n) == 0 || n < 0) {
		return std::format("{}.n_events (a non-negative integer) is required", p);
	}
	const auto count = static_cast<std::size_t>(n);
	identity["n_events"] = n;
	const amrex::ParmParse pe(p + ".events");
	std::array<std::vector<double>, 11> raw;
	for (std::size_t k = 0; k < raw.size(); ++k) {
		if (n == 0 ? pe.contains(event_columns[k]) : (pe.queryarr(event_columns[k], raw[k]) == 0 || raw[k].size() != count)) {
			return std::format("{}.events.{} must have {}.n_events = {} entries", p, event_columns[k], p, n);
		}
	}
	// Classify every value before comparing it or computing with it: no input raises a floating-point exception.
	const auto integer = [](double x) { return x >= 0. && x < 0x1p53 && x == std::floor(x); };
	std::vector<ManualEvent> events(count);
	for (std::size_t i = 0; i < count; ++i) {
		std::array<double, 11> v{};
		for (std::size_t k = 0; k < v.size(); ++k) {
			v[k] = raw[k][i];
		}
		if (!std::ranges::all_of(v, [](double x) { return std::isfinite(x); })) {
			return std::format("{}: entry {} has a non-finite value", p, i);
		}
		if (!integer(v[0]) || !integer(v[1]) || v[1] >= static_cast<double>(sources)) {
			return std::format("{}: event {:.17g} needs a non-negative integer id and a parent row below {}", p, v[0], sources);
		}
		if (!(v[2] > 0.) || !(v[6] > 0.) || !(v[7] >= 0.)) {
			return std::format("{}: event {:.17g} needs time > 0, ejecta_mass > 0 and thermal_energy >= 0", p, v[0]);
		}
		auto &e = events[i];
		e.id = v[0];
		e.source = v[1];
		double v2 = 0.;
		double kinetic = 0.;
		double energy = 0.;
		double momentum = 0.;
		bool finite = finiteProduct(v[2], factor[0], e.time) && finiteProduct(v[3], factor[1], e.x) && finiteProduct(v[4], factor[1], e.y) &&
			      finiteProduct(v[5], factor[1], e.z) && finiteProduct(v[6], factor[2], e.mass) && finiteProduct(v[7], factor[3], e.thermal) &&
			      finiteProduct(v[8], factor[4], e.vx) && finiteProduct(v[9], factor[4], e.vy) && finiteProduct(v[10], factor[4], e.vz);
		for (const double u : {e.vx, e.vy, e.vz}) {
			double square = 0.;
			finite = finite && finiteProduct(u, u, square) && finiteSum(v2, square, v2);
		}
		finite = finite && finiteProduct(0.5 * e.mass, v2, kinetic) && finiteSum(e.thermal, kinetic, energy) &&
			 finiteProduct(e.mass, std::sqrt(v2), momentum);
		if (!finite) {
			return std::format("{}: event {:.17g} overflows in CGS, momentum or energy", p, v[0]);
		}
	}
	std::vector<std::size_t> order(count);
	std::iota(order.begin(), order.end(), std::size_t{0});
	std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return events[a].id < events[b].id; });
	if (std::ranges::adjacent_find(order, [&](std::size_t a, std::size_t b) { return events[a].id == events[b].id; }) != order.end()) {
		return std::format("{}: duplicate event_id", p);
	}
	std::ranges::sort(order, [&](std::size_t a, std::size_t b) {
		return events[a].time < events[b].time || (events[a].time == events[b].time && events[a].id < events[b].id);
	});
	EventList list{.channel = p, .tracer = tracer, .events = {}, .identity = {}};
	for (std::size_t k = 0; k < raw.size(); ++k) {
		std::vector<double> sorted;
		sorted.reserve(count);
		for (const auto i : order) {
			sorted.push_back(raw[k][i]);
		}
		identity["events"][std::string(event_columns[k])] = sorted;
	}
	list.identity = YAML::Dump(identity);
	list.events.reserve(count);
	for (const auto i : order) {
		list.events.push_back(events[i]);
	}
	out = std::move(list);
	return {};
}
} // namespace detail

enum class EventSelection { single, snia, nsm };

/// Read the manual event list from old_snia.* or old_nsm.*. `sources` is the number of catalogue rows. No MPI
/// collective. On failure the message is non-empty and `out` is unchanged.
inline auto readEventList(std::size_t sources, EventList &out, EventSelection selection = EventSelection::single) -> std::string
{
	const std::array<std::string, 2> prefix{"old_snia", "old_nsm"};
	std::array<int, 2> enabled{};
	for (std::size_t c = 0; c < prefix.size(); ++c) {
		amrex::ParmParse(prefix[c]).query("enabled", enabled[c]);
		if (enabled[c] != 0 && enabled[c] != 1) {
			return prefix[c] + ".enabled must be 0 or 1";
		}
		if (const auto key = detail::foreignKey(prefix[c]); !key.empty()) {
			return key + " is not a key of the manual event list; rates and other models are not supported";
		}
	}
	// A standalone plan has no second clock. The joint transfer explicitly requests each list.
	if (selection == EventSelection::snia) {
		enabled[1] = 0;
	} else if (selection == EventSelection::nsm) {
		enabled[0] = 0;
	} else if (enabled[0] == 1 && enabled[1] == 1) {
		return "the manual SNIa and NSM lists cannot both be enabled in a single plan";
	}
	if (enabled[0] == 0 && enabled[1] == 0) {
		EventList off;
		YAML::Node identity;
		identity["schema"] = detail::event_list_schema;
		identity["channel"] = "";
		off.identity = YAML::Dump(identity);
		out = std::move(off);
		return {};
	}
	return detail::readChannel(prefix[enabled[0] == 1 ? 0 : 1], sources, out);
}
} // namespace quokka::fixed_disk
#endif
