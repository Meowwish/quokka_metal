// SPDX-License-Identifier: MIT
/// \file testSSPJointFeedback.cpp
/// \brief Fixed-source feedback on a stationary mesh. Synthetic events and wind parameters.
#include "AMReX_VisMF.H"
#include "QuokkaSimulation.hpp"
#include "particles/ssp_agb_k16.hpp"
#include "particles/ssp_joint_feedback.hpp"
#include "util/time_units.hpp"
#include <fstream>

struct JointProblem {};
template <> struct Physics_Traits<JointProblem> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr int numPassiveScalars = 24;
};
namespace
{
namespace disk = quokka::fixed_disk;
using Transfer = disk::JointTransfer<JointProblem>;
using JointHydro = HydroSystem<JointProblem>;
constexpr int first = JointHydro::scalar0_index;
constexpr double split = 1.5e12;
constexpr double finish = 5.e12;
constexpr std::array<double, 4> wind{2.e5, -3.e5, 4.e5, 1.e12};
void writeState(std::string const &path, YAML::Node meta, Transfer const &tx, amrex::MultiFab const &gas)
{
	if (amrex::ParallelDescriptor::IOProcessor()) {
		meta["joint"] = tx.checkpoint();
		std::ofstream file(path + ".yaml");
		file << meta << '\n';
		file.close();
		AMREX_ALWAYS_ASSERT(file.good());
	}
	amrex::VisMF::Write(gas, path);
}
void rejection(Transfer &tx, disk::Population const &pop, disk::Particles &pc, amrex::MultiFab const &gas, bool overdraw, bool defer, bool isotopeFault)
{
	amrex::MultiFab bad(gas.boxArray(), gas.DistributionMap(), gas.nComp(), 0);
	amrex::MultiFab::Copy(bad, gas, 0, 0, gas.nComp(), 0);
	if (defer) {
		bad.setVal(1.e10, 0, 1, 0);
	}
	if (!overdraw) {
		// Corrupt one cell owned by the rank that actually receives a first-step event.
		// Prefer NSM to exercise rejection after both the wind and Ia have been staged.
		disk::EventList list;
		AMREX_ALWAYS_ASSERT(disk::readEventList(pop.rows().size(), list, disk::EventSelection::nsm).empty());
		if (list.events.empty() || list.events.front().time > split) {
			AMREX_ALWAYS_ASSERT(disk::readEventList(pop.rows().size(), list, disk::EventSelection::snia).empty());
		}
		AMREX_ALWAYS_ASSERT(!list.events.empty() && list.events.front().time <= split);
		auto const &event = list.events.front();
		const std::array pos{event.x, event.y, event.z};
		const auto cell = pc.Geom(0).CellIndex(pos.data());
		bad.setVal(1.e10, amrex::Box(cell, cell), first + list.tracer - (isotopeFault ? 3 : 0), 1, 0);
	}
	amrex::MultiFab before(gas.boxArray(), gas.DistributionMap(), gas.nComp(), 0);
	amrex::MultiFab::Copy(before, bad, 0, 0, gas.nComp(), 0);
	auto const balances = tx.remaining();
	const auto saved = YAML::Dump(tx.checkpoint());
	const auto error = tx.advance(pc, bad, 0., split, false);
	amrex::Print() << "Rejected step: " << error << '\n';
	AMREX_ALWAYS_ASSERT(overdraw || error == (isotopeFault ? "unresolved event isotope increment" : "unresolved event mass increment"));
	if (overdraw) {
		AMREX_ALWAYS_ASSERT(error.find(defer ? "pending AGB" : "parent mass") != std::string::npos);
	}
	AMREX_ALWAYS_ASSERT(YAML::Dump(tx.checkpoint()) == saved && balances == tx.remaining() && disk::detail::validParticles(pc, pop, balances));
	amrex::MultiFab::Subtract(before, bad, 0, 0, gas.nComp(), 0);
	for (int c = 0; c < gas.nComp(); ++c) {
		AMREX_ALWAYS_ASSERT(before.norm0(c) == 0.);
	}
}
} // namespace

auto problem_main() -> int
{
	quokka::registerTimeUnitConstants();
	const amrex::ParmParse pp("test");
	auto flag = [&](std::string const &name, bool defaultValue = false) {
		pp.query(name, defaultValue);
		return defaultValue;
	};
	const bool agb = flag("agb", true);
	const bool restart = flag("restart");
	std::vector<std::string> layout;
	pp.getarr("isotopes", layout);
	const amrex::RealBox bounds({0., 0., -300. * C::parsec}, {200. * C::parsec, 200. * C::parsec, 500. * C::parsec});
	const amrex::Geometry geom(amrex::Box({0, 0, 0}, {15, 15, 63}), bounds, 0, {1, 1, 0});
	amrex::BoxArray grids(geom.Domain());
	grids.maxSize(8);
	const amrex::DistributionMapping dm(grids);
	auto meta = restart ? YAML::LoadFile("checkpoint.yaml") : YAML::Node(YAML::NodeType::Map);
	disk::Population pop;
	pop.initialize(geom, meta, restart);
	auto pc = pop.distribute(geom, dm, grids);
	AMREX_ALWAYS_ASSERT(pc != nullptr);
	const double age = pop.groupConfig(0).age;
	quokka::ssp_response::Table model{.model_id = "test",
					  .covers = "AGB",
					  .ages = {age, age + split, age + finish},
					  .metallicities = {0.014},
					  .isotopes = {"C12", "N14", "O16"},
					  .F_mass = {0., 0.06, 0.10},
					  .F_iso = {0., .01, .015, 0., .005, .009, 0., .001, .003},
					  .provenance = "synthetic joint test"};
	const bool paired = flag("paired");
	if (paired) {
		AMREX_ALWAYS_ASSERT(pop.groupCount() == 2 && pop.groupConfig(1).age == age + finish);
		model.ages.push_back(age + 2. * finish);
		model.F_mass.push_back(.14);
		model.F_iso = {0., .01, .015, .017, 0., .005, .009, .018, 0., .001, .003, .004};
	}
	std::string path;
	if (amrex::ParmParse("old_agb").query("table", path) != 0) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!paired, "paired fixture requires the synthetic table");
		AMREX_ALWAYS_ASSERT(agb && quokka::ssp_response::readK16(path, layout, model).empty());
	}
	const quokka::ssp_response::DeviceTable table(model);
	Transfer tx(pop, agb ? &table : nullptr);
	std::array<disk::EventPattern, 2> patterns{};
	std::array<double, 2> expectedMass{};
	const bool massOnly = flag("mass_only");
	for (int k = 0; k < 2; ++k) {
		int enabled = 0;
		amrex::ParmParse(k == 0 ? "old_snia" : "old_nsm").query("enabled", enabled);
		if (enabled == 0) {
			continue;
		}
		pp.get(k == 0 ? "expected_snia_Msun" : "expected_nsm_Msun", expectedMass[k]);
		AMREX_ALWAYS_ASSERT(std::isfinite(expectedMass[k]) && expectedMass[k] > 0.);
		if (!massOnly) {
			patterns[k].names = layout;
			pp.getarr(k == 0 ? "fractions" : "nsm_fractions", patterns[k].fractions);
			pp.get(k == 0 ? "snia_provenance" : "nsm_provenance", patterns[k].provenance);
		}
	}
	const auto saved = meta["joint"];
	if (restart) {
		// Damage only the last ledger comparison on one rank. Even the particle restore must wait.
		auto bad = YAML::Clone(saved);
		if (amrex::ParallelDescriptor::MyProc() == 0) {
			bad["released"][1][0] = -1.;
		}
		AMREX_ALWAYS_ASSERT(!tx.initialize(*pc, layout, patterns, "synthetic prior losses", wind, finish, split, &bad).empty());
		std::vector<double> original;
		original.reserve(pop.rows().size());
		for (auto const &row : pop.rows()) {
			original.push_back(row[3]);
		}
		AMREX_ALWAYS_ASSERT(tx.remaining().empty() && disk::detail::validParticles(*pc, pop, original));
	}
	const auto init = tx.initialize(*pc, layout, patterns, "synthetic prior losses", wind, finish, restart ? split : 0., restart ? &saved : nullptr);
	if (!init.empty()) {
		amrex::Print() << "Restart or setup refused: " << init << '\n';
		return 2;
	}
	amrex::MultiFab gas(grids, dm, JointHydro::nvar_, 0);
	const amrex::Box slab({0, 0, 56}, {15, 15, 63});
	const bool wait = flag("wait");
	if (restart) {
		amrex::VisMF::Read(gas, "checkpoint");
	} else {
		gas.setVal(0.);
		gas.setVal(1.e-24, 0, 1, 0);
		gas.setVal(1.e-19, 1, 1, 0);
		gas.setVal(1.005e-12, JointHydro::energy_index, 1, 0);
		gas.setVal(1.e-12, JointHydro::internalEnergy_index, 1, 0);
		gas.setVal(1.e-28, first + 3, 6, 0);
		const bool overdraw = flag("overdraw");
		rejection(tx, pop, *pc, gas, overdraw, flag("defer"), flag("isotope_fault"));
		if (overdraw) {
			return 0;
		}
		// Force loss of wind precision only above all first-batch event stencils.
		if (wait) {
			gas.setVal(1.e10, slab, 0, 1);
		}
		const auto error = tx.advance(*pc, gas, 0., split, false);
		if (!error.empty()) {
			amrex::Print() << error << '\n';
			return 3;
		}
		if (flag("save")) {
			writeState("checkpoint", meta, tx, gas);
		}
	}
	if (wait) {
		const auto record = tx.checkpoint();
		AMREX_ALWAYS_ASSERT(record["schedule"]["committed_s"].as<double>() == 0. && record["old_snia"]["applied_s"].size() == 4);
		AMREX_ALWAYS_ASSERT(gas.sum(first + 15) == 0. && gas.sum(first + 19) > 0.);
		gas.setVal(1.e-24, slab, 0, 1);
	}
	const auto error = tx.advance(*pc, gas, split, finish, true);
	if (!error.empty()) {
		amrex::Print() << error << '\n';
		return 4;
	}
	const auto state = tx.checkpoint();
	AMREX_ALWAYS_ASSERT(disk::detail::validParticles(*pc, pop, tx.remaining()));
	const double volume = std::pow(geom.CellSize(0), 3);
	double released = 0.;
	for (int k = 0; k < 2; ++k) {
		const int tracer = first + 19 + 4 * k;
		const double outside = state["lower"][k][0].as<double>() + state["upper"][k][0].as<double>();
		const auto mass = state["released"][k][0].as<double>();
		if (expectedMass[k] == 0.) {
			AMREX_ALWAYS_ASSERT(mass == 0. && outside == 0. && gas.norm0(tracer) == 0.);
		} else {
			AMREX_ALWAYS_ASSERT(outside > 0. && std::abs(mass / C::M_solar - expectedMass[k]) < 1.e-9);
			AMREX_ALWAYS_ASSERT(std::abs((gas.sum(tracer) * volume + outside) / mass - 1.) < 1.e-10);
		}
		released += mass;
		for (int i = 0; i < 3; ++i) {
			const double expected = patterns[k].fractions.empty() ? 0. : gas.sum(tracer) * patterns[k].fractions[i];
			AMREX_ALWAYS_ASSERT(std::abs(gas.sum(tracer - 3 + i) - expected) <= 1.e-10 * expected);
		}
	}
	for (int i = 0; i < 3; ++i) {
		const double total = gas.sum(first + i);
		const double parts = gas.sum(first + 12 + i) + gas.sum(first + 16 + i) + gas.sum(first + 20 + i);
		AMREX_ALWAYS_ASSERT(std::abs(total - parts) <= 1.e-10 * total);
	}
	for (int i = 3; i < 9; ++i) {
		AMREX_ALWAYS_ASSERT(gas.min(first + i) == 1.e-28 && gas.max(first + i) == 1.e-28);
	}
	double debit = 0.;
	double initial = 0.;
	for (std::size_t i = 0; i < pop.rows().size(); ++i) {
		initial += pop.rows()[i][3];
		debit += pop.rows()[i][3] - tx.remaining()[i];
	}
	const double windLoss = agb ? state["wind"]["outside_g"][0].as<double>() + state["wind"]["outside_g"][4].as<double>() : 0.;
	const double windMass = gas.sum(first + 15) * volume + windLoss;
	AMREX_ALWAYS_ASSERT((windMass > 0.) == agb && std::abs(debit - released - windMass) < 1.e-12 * (released + windMass) + 1.e-15 * initial);
	if (paired) {
		// Independently expected total mass and carbon from the two segments.
		double mass = 0.;
		double carbon = 0.;
		std::array<double, 2> current{};
		for (std::size_t i = 0; i < pop.rows().size(); ++i) {
			const auto &row = pop.rows()[i];
			current.at(pop.groupIndex(i)) += row[3];
			const bool young = pop.groupIndex(i) == 0;
			AMREX_ALWAYS_ASSERT(row[4] == row[3] / (young ? .8 : .6));
			mass += row[4] * (young ? .1 : .04);
			carbon += row[4] * (young ? .015 : .002);
		}
		// Full-column weights precede truncation at -300 and +500 pc.
		for (std::size_t k = 0; k < 2; ++k) {
			const double h = k == 0 ? 120. : 410.;
			const double fraction = .5 * (300. / std::hypot(300., h) + 500. / std::hypot(500., h));
			const double expected = 42. * (k == 0 ? .4 : .6) * 200. * 200. * fraction;
			AMREX_ALWAYS_ASSERT(std::abs(current[k] / C::M_solar / expected - 1.) < 1.e-12);
		}
		const auto edge = state["wind"]["outside_g"].as<std::vector<double>>();
		AMREX_ALWAYS_ASSERT(std::abs(windMass / mass - 1.) < 1.e-10);
		AMREX_ALWAYS_ASSERT(std::abs((gas.sum(first + 12) * volume + edge[1] + edge[5]) / carbon - 1.) < 1.e-10);
	}
	if (flag("dump")) {
		writeState("final", meta, tx, gas);
	}
	amrex::Print() << "Joint inventory and mesh passed for " << tx.remaining().size() << " parents\n";
	return 0;
}
