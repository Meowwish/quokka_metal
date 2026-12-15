// SPDX-License-Identifier: MIT
/// \file testPrescribedEvents.cpp
/// \brief Manual list preparation only. This test does not evolve a gas state.
#include "QuokkaSimulation.hpp"
#include "particles/prescribed_event_plan.hpp"

#include <fstream>
#include <iomanip>

namespace
{
namespace disk = quokka::fixed_disk;
void checkBatch(disk::EventPlan const &plan, disk::EventBatch const &batch, bool dump)
{
	disk::EventAmounts sum{};
	std::ofstream stream;
	if (dump && amrex::ParallelDescriptor::IOProcessor()) {
		stream.open("batch" + std::to_string(batch.first) + ".txt");
		stream << std::setprecision(std::numeric_limits<double>::max_digits10);
	}
	auto add = [&](disk::EventCell const &cell, disk::EventAmounts const &part) {
		if (stream.is_open()) {
			stream << cell[0] << " " << cell[1] << " " << cell[2];
		}
		for (std::size_t c = 0; c < sum.size(); ++c) {
			sum[c] += part[c];
			if (stream.is_open()) {
				stream << " " << part[c];
			}
		}
		if (stream.is_open()) {
			for (std::size_t j = 0; j < 3; ++j) {
				stream << " " << plan.isotopeMass(part, j);
			}
			stream << "\n";
		}
	};
	add({0, 0, -1}, batch.lower);
	add({0, 0, 64}, batch.upper);
	for (auto const &[cell, part] : batch.cells) {
		add(cell, part);
	}
	AMREX_ALWAYS_ASSERT(sum == batch.released);
	AMREX_ALWAYS_ASSERT(plan.isotopeMass(sum, 0) == sum[0] / 16. && plan.isotopeMass(sum, 1) == sum[0] / 128. &&
			    plan.isotopeMass(sum, 2) == sum[0] / 2048.);
	double total = 0.;
	for (auto const &[row, mass] : batch.debit) {
		total += mass;
		if (stream.is_open()) {
			stream << "parent " << row << " " << mass << "\n";
		}
	}
	AMREX_ALWAYS_ASSERT(total == sum[0]);
}
} // namespace

auto problem_main() -> int
{
	quokka::registerTimeUnitConstants();
	const amrex::ParmParse pp("test");
	bool reject = false;
	bool dump = false;
	bool resume = false;
	bool pause = false;
	pp.query("reject", reject);
	pp.query("dump", dump);
	pp.query("resume", resume);
	pp.query("pause", pause);
	disk::EventPattern pattern{.names = {}, .fractions = {}, .provenance = "synthetic validation only"};
	pp.getarr("isotopes", pattern.names);
	pp.getarr("fractions", pattern.fractions);
	const amrex::RealBox bounds({0., 0., -300. * C::parsec}, {200. * C::parsec, 200. * C::parsec, 500. * C::parsec});
	const amrex::Geometry geom(amrex::Box({0, 0, 0}, {15, 15, 63}), bounds, 0, {1, 1, 0});
	YAML::Node meta(YAML::NodeType::Map);
	disk::Population pop;
	pop.initialize(geom, meta, false);
	std::vector<double> available;
	for (auto const &row : pop.rows()) {
		available.push_back(row[3]);
	}
	disk::EventPlan plan;
	constexpr double split = 1.5e12;
	const auto saved = resume ? YAML::LoadFile("events.yaml") : YAML::Node{};
	const auto error = plan.initialize(pop, geom, pattern, resume ? split : 0., resume ? &saved : nullptr);
	if (!error.empty()) {
		amrex::Print() << "Event list rejected: " << error << "\n";
		return reject && error.find("cannot both be enabled") != std::string::npos ? 0 : 1;
	}
	std::string expected;
	if (pp.query("expected", expected) != 0 && expected != plan.channel()) {
		return 1;
	}
	if (reject) {
		return 1;
	}
	if (!resume) {
		const auto initial = YAML::Load(YAML::Dump(plan.checkpoint()));
		disk::EventPlan restored;
		AMREX_ALWAYS_ASSERT(restored.initialize(pop, geom, pattern, 0., &initial).empty());
	}
	disk::EventBatch batch;
	if (plan.events().empty()) {
		AMREX_ALWAYS_ASSERT(plan.advance(0., 5.e12, available, batch).empty() && batch.count == 0 && batch.cells.empty() && batch.debit.empty());
		amrex::Print() << "Empty schedule passed\n";
		return 0;
	}
	AMREX_ALWAYS_ASSERT(pattern.names.size() == 3 && plan.events().size() == 8 && plan.events()[2].id == 13 && plan.events()[3].id == 14 &&
			    plan.tracer() == 17);
	if (!resume) {
		AMREX_ALWAYS_ASSERT(plan.advance(0., 1.e11, available, batch).empty() && batch.count == 0);
		const auto before = YAML::Dump(plan.checkpoint());
		auto shortfall = available;
		if (amrex::ParallelDescriptor::MyProc() == amrex::ParallelDescriptor::NProcs() - 1) {
			shortfall[2] = 0.05 * C::M_solar;
		}
		batch.count = 99;
		if (amrex::ParallelDescriptor::NProcs() > 1) {
			auto stale = available;
			if (amrex::ParallelDescriptor::MyProc() != 0) {
				stale[0] *= 0.9;
			}
			AMREX_ALWAYS_ASSERT(!plan.advance(1.e11, split, stale, batch).empty());
			AMREX_ALWAYS_ASSERT(batch.count == 99 && YAML::Dump(plan.checkpoint()) == before);
			const double end = amrex::ParallelDescriptor::MyProc() == 0 ? split : split + 1.;
			AMREX_ALWAYS_ASSERT(!plan.advance(1.e11, end, available, batch).empty());
			AMREX_ALWAYS_ASSERT(batch.count == 99 && YAML::Dump(plan.checkpoint()) == before);
		}
		AMREX_ALWAYS_ASSERT(!plan.advance(1.e11, split, shortfall, batch).empty());
		AMREX_ALWAYS_ASSERT(batch.count == 99 && YAML::Dump(plan.checkpoint()) == before);
		AMREX_ALWAYS_ASSERT(plan.advance(1.e11, split, available, batch).empty() && batch.first == 0 && batch.count == 4);
		checkBatch(plan, batch, dump);
		AMREX_ALWAYS_ASSERT(batch.debit.size() == 3 && batch.debit.at(2) > 0.05 * C::M_solar);
		const auto record = YAML::Load(YAML::Dump(plan.checkpoint()));
		auto changed = YAML::Clone(record);
		if (amrex::ParallelDescriptor::MyProc() == 0) {
			changed["applied_s"][0] = 1.e12;
		}
		disk::EventPlan restored;
		AMREX_ALWAYS_ASSERT(!restored.initialize(pop, geom, pattern, split, &changed).empty());
		AMREX_ALWAYS_ASSERT(restored.initialize(pop, geom, pattern, split, &record).empty());
		plan = std::move(restored);
		if (dump && amrex::ParallelDescriptor::IOProcessor()) {
			std::ofstream("events.yaml") << record;
		}
		if (pause) {
			return 0;
		}
	}
	AMREX_ALWAYS_ASSERT(plan.advance(split, 5.e12, available, batch).empty() && batch.first == 4 && batch.count == 4);
	checkBatch(plan, batch, dump);
	AMREX_ALWAYS_ASSERT(batch.lower[0] > 0. && batch.upper[0] > 0.);
	if (dump && amrex::ParallelDescriptor::IOProcessor()) {
		std::ofstream("final.yaml") << plan.checkpoint();
	}
	amrex::Print() << "Manual schedule passed " << plan.channel() << "\n";
	return 0;
}
