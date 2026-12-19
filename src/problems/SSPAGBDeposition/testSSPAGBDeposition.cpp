// SPDX-License-Identifier: MIT
/// \file testSSPAGBDeposition.cpp
/// \brief Deposition with periodic xy and periodic or open z. No hydro advance, cooling, gravity or other feedback.
#include "AMReX_VisMF.H"
#include "QuokkaSimulation.hpp"
#include "particles/ssp_agb_feedback.hpp"
#include "util/time_units.hpp"

#include <cmath>
#include <format>
#include <fstream>

struct DepositProblem {};
template <> struct Physics_Traits<DepositProblem> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr int numPassiveScalars = 11;
};
namespace
{
using DiskHydro = HydroSystem<DepositProblem>;
namespace disk = quokka::fixed_disk;
namespace ssp = quokka::ssp_response;
using Transfer = disk::AGBTransfer<DepositProblem>;
constexpr double dt = quokka::Myr_in_s;
constexpr double start = 5. * quokka::Gyr_in_s;
constexpr std::array<double, 4> wind{2.e5, -3.e5, 4.e5, 1.e12}; // test values, CGS

void save(YAML::Node meta, Transfer const &transfer, std::string const &path)
{
	if (amrex::ParallelDescriptor::IOProcessor()) {
		meta["transfer"] = transfer.checkpoint();
		std::ofstream stream(path);
		stream << meta << '\n';
		stream.close();
		AMREX_ALWAYS_ASSERT(stream.good());
	}
}

// A source at the cell centre has W(1 cell)/W(0) = (1 - 1/2)^4 (1 + 4/2) = 3/16.
// Exercise the overdraw path with the same kernel and check that it has no side effects.
void checkKernel()
{
	amrex::Gpu::DeviceScalar<int> result(0);
	auto *ok = result.dataPtr();
	amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int) {
		disk::Particles::ParticleType p{};
		for (int d = 0; d < 3; ++d) {
			p.pos(d) = 2.5;
		}
		const amrex::GpuArray<double, 3> lo{0., 0., 0.};
		const amrex::GpuArray<double, 3> inv{1., 1., 1.};
		amrex::GpuArray<double, 125> cells{};
		const amrex::Array4<double> scratch(cells.data(), amrex::Dim3{.x = 0, .y = 0, .z = 0}, amrex::Dim3{.x = 5, .y = 5, .z = 5}, 1);
		const double q = 0x1p-40;
		const double amount = 1.;
		double debit = -1.;
		p.rdata(disk::currentMass) = 0.25;
		if (disk::depositAGB(p, lo, inv, scratch, &amount, &q, 1, &debit) || debit != -1. || p.rdata(disk::currentMass) != 0.25) {
			return;
		}
		for (const double m : cells) {
			if (m != 0.) {
				return;
			}
		}
		p.rdata(disk::currentMass) = 2.;
		if (!disk::depositAGB(p, lo, inv, scratch, &amount, &q, 1, &debit)) {
			return;
		}
		double sum = 0.;
		for (const double m : cells) {
			sum += m;
		}
		if (sum == debit && std::abs(q * sum - 1.) < 64. * q && scratch(2, 2, 2, 0) > 0. &&
		    std::abs(scratch(1, 2, 2, 0) - 3. * scratch(2, 2, 2, 0) / 16.) <= 1. && scratch(0, 2, 2, 0) == 0.) {
			*ok = 1;
		}
	});
	AMREX_ALWAYS_ASSERT(result.dataValue() == 1);
}

void checkRejection(Transfer &transfer, disk::Particles &pc, amrex::MultiFab &state, disk::Population const &pop)
{
	// Invalidate the gas on one rank after the mass stencil has been constructed.
	amrex::MultiFab invalid(state.boxArray(), state.DistributionMap(), state.nComp(), 0);
	amrex::MultiFab::Copy(invalid, state, 0, 0, state.nComp(), 0);
	// A narrow disk can leave whole ranks untouched. Inject the fault on one
	// rank that received ejecta from these fixed sources in the first step.
	const int rank = amrex::ParallelDescriptor::MyProc();
	int owner = state.max(DiskHydro::nvar_ - 1, 0, true) > 0. ? rank : -1;
	amrex::ParallelDescriptor::ReduceIntMax(owner);
	AMREX_ALWAYS_ASSERT(owner >= 0);
	const bool fault = rank == owner;
	if (fault) {
		invalid.setVal(-1., DiskHydro::density_index, 1, 0);
	}
	const auto snapshot = transfer.checkpoint();
	const auto error = transfer.advance(pc, invalid, dt, 2. * dt);
	AMREX_ALWAYS_ASSERT(error == "invalid gas after AGB return");
	AMREX_ALWAYS_ASSERT(YAML::Dump(snapshot) == YAML::Dump(transfer.checkpoint()));
	AMREX_ALWAYS_ASSERT(disk::detail::validParticles(pc, pop, snapshot["remaining_g"].as<std::vector<double>>()));
	if (fault) {
		AMREX_ALWAYS_ASSERT(invalid.min(0, 0, true) == -1. && invalid.max(0, 0, true) == -1.);
		amrex::MultiFab::Copy(invalid, state, 0, 0, 1, 0);
	}
	amrex::MultiFab::Subtract(invalid, state, 0, 0, state.nComp(), 0);
	for (int c = 0; c < state.nComp(); ++c) {
		AMREX_ALWAYS_ASSERT(invalid.norm0(c) == 0.);
	}
}

// Reject initialization errors unconditionally: a failed assertion can return on some MPI stacks, and a run
// must never continue with a rejected table or with the fixture in its place.
void require(bool ok, std::string const &what)
{
	if (!ok) {
		ssp::fail("SSPAGBDeposition: " + what);
	}
}

// Sum the two exterior contributions for each field. These are parts of the injection
// stencil, not fluxes of gas through the faces.
auto outside(YAML::Node const &snapshot, bool openZ) -> std::array<double, 3>
{
	require(snapshot["outside_g"].IsDefined() == openZ, "unexpected outside ledger");
	if (!openZ) {
		return {};
	}
	const auto m = snapshot["outside_g"].as<std::array<double, 6>>();
	for (const int b : {0, 3}) {
		require(m[b] >= 0. && m[b + 1] >= 0. && m[b + 2] >= 0. && m[b + 1] + m[b + 2] <= m[b] * (1. + ssp::isotope_budget_rtol),
			"invalid exterior budget");
	}
	return {m[0] + m[3], m[1] + m[4], m[2] + m[5]};
}

// Mass on the mesh in component `comp` [g] against `expected` [g]: nothing where nothing is expected.
void checkMesh(amrex::MultiFab const &state, int comp, double volume, double expected, std::string const &what)
{
	const double mass = state.sum(comp) * volume;
	require(expected > 0. ? std::abs(mass / expected - 1.) < 1.e-10 : mass == 0.,
		std::format("{}: {:.17g} g on the mesh, {:.17g} g expected", what, mass, expected));
}

// In the periodic two-group fixture, one Myr spans different table segments.
// Check that the mixture retains both compositions and each parent pays its own debit.
void checkGroups(Transfer &transfer, disk::Particles &pc, amrex::MultiFab &state, disk::Population const &pop, double volume)
{
	AMREX_ALWAYS_ASSERT(pop.groupCount() == 2 && pop.rows().size() == 2);
	const double a = pop.rows()[0][4];
	const double b = pop.rows()[1][4];
	const double mass = a / 32. + b / 16.;
	const auto integrated = [&](int c) { return state.sum(c) * volume; };
	const double initialMass = integrated(DiskHydro::density_index);
	const double energy = integrated(DiskHydro::energy_index);
	const std::array momentum{integrated(DiskHydro::x1Momentum_index), integrated(DiskHydro::x2Momentum_index), integrated(DiskHydro::x3Momentum_index)};
	AMREX_ALWAYS_ASSERT(transfer.advance(pc, state, 0., dt).empty());
	const auto remaining = transfer.checkpoint()["remaining_g"].as<std::vector<double>>();
	AMREX_ALWAYS_ASSERT(disk::detail::validParticles(pc, pop, remaining));
	AMREX_ALWAYS_ASSERT(std::abs((pop.rows()[0][3] - remaining[0]) / a - 1. / 32.) < 1.e-11);
	AMREX_ALWAYS_ASSERT(std::abs((pop.rows()[1][3] - remaining[1]) / b - 1. / 16.) < 1.e-11);
	checkMesh(state, DiskHydro::nvar_ - 1, volume, mass, "old AGB mass tracer");
	for (const int offset : {0, 6, 8}) {
		checkMesh(state, DiskHydro::scalar0_index + offset, volume, (a + 3. * b) / 256., "C12");
		checkMesh(state, DiskHydro::scalar0_index + offset + 1, volume, (a + 2. * b) / 512., "N14");
	}
	double specific = wind[3];
	for (int d = 0; d < 3; ++d) {
		specific += 0.5 * wind[d] * wind[d];
		const double change = integrated(DiskHydro::x1Momentum_index + d) - momentum[d];
		AMREX_ALWAYS_ASSERT(std::abs(change / (mass * wind[d]) - 1.) < 1.e-9);
	}
	AMREX_ALWAYS_ASSERT(std::abs((integrated(DiskHydro::density_index) - initialMass) / mass - 1.) < 1.e-9);
	AMREX_ALWAYS_ASSERT(std::abs((integrated(DiskHydro::energy_index) - energy) / (mass * specific) - 1.) < 1.e-9);
}

} // namespace

auto problem_main() -> int
{
	quokka::registerTimeUnitConstants();
	checkKernel();
	bool kernelOnly = false;
	amrex::ParmParse("test").query("kernel_only", kernelOnly);
	if (kernelOnly) {
		return 0;
	}
	bool restart = false;
	bool dump = false;
	bool openZ = false;
	amrex::ParmParse("test").query("open_z", openZ);
	amrex::ParmParse("test").query("restart", restart);
	amrex::ParmParse("test").query("dump", dump);
	amrex::Vector<std::string> layout;
	amrex::ParmParse("old_agb").getarr("isotopes", layout);
	const amrex::RealBox bounds({0., 0., -300. * C::parsec}, {200. * C::parsec, 200. * C::parsec, 500. * C::parsec});
	const amrex::Geometry geom(amrex::Box({0, 0, 0}, {15, 15, 63}), bounds, 0, {1, 1, openZ ? 0 : 1});
	amrex::BoxArray grids(geom.Domain());
	grids.maxSize(8);
	const amrex::DistributionMapping dm(grids);
	constexpr auto file = "source.yaml";
	YAML::Node meta = restart ? YAML::LoadFile(file) : YAML::Node(YAML::NodeType::Map);
	disk::Population pop;
	pop.initialize(geom, meta, restart);
	auto pc = pop.distribute(geom, dm, grids);
	AMREX_ALWAYS_ASSERT(pc != nullptr);
	const ssp::Table fixture{.model_id = "test-only",
				 .covers = "AGB",
				 .ages = {start, start + dt / 2, start + dt, start + 2 * dt},
				 .metallicities = {0.014},
				 .isotopes = {"C12", "N14"},
				 .F_mass = {.125, .125, .15625, .21875},
				 .F_iso = {0., 0., 1. / 256, 4. / 256, 0., 0., 1. / 512, 3. / 512},
				 .provenance = "artificial deposition test"};
	const ssp::DeviceTable table(fixture);
	Transfer transfer(pop, table);
	const auto saved = meta["transfer"];
	constexpr auto survival = "synthetic previous losses";
	const auto error = transfer.initialize(*pc, layout, survival, wind, restart ? dt : 0., restart ? &saved : nullptr);
	require(error.empty(), error);
	const double volume = std::pow(geom.CellSize(0), 3);
	amrex::MultiFab state(grids, dm, DiskHydro::nvar_, 0);
	if (restart) {
		amrex::VisMF::Read(state, "mesh");
	} else {
		state.setVal(0.);
		state.setVal(1.e-24, 0, 1, 0);
		state.setVal(1.e-19, 1, 1, 0);
		state.setVal(1.005e-12, DiskHydro::energy_index, 1, 0);
		state.setVal(1.e-12, DiskHydro::internalEnergy_index, 1, 0);
		state.setVal(1.e-28, DiskHydro::scalar0_index + 2, 4, 0);
		int groups = 0;
		amrex::ParmParse("test").query("groups", groups);
		if (groups != 0) {
			checkGroups(transfer, *pc, state, pop, volume);
			return 0;
		}
		AMREX_ALWAYS_ASSERT(transfer.advance(*pc, state, 0., dt / 2).empty());
		AMREX_ALWAYS_ASSERT(state.sum(DiskHydro::nvar_ - 1) == 0.);
		AMREX_ALWAYS_ASSERT(transfer.advance(*pc, state, dt / 2, dt).empty());
		save(meta, transfer, file);
		amrex::VisMF::Write(state, "mesh");
	}
	checkRejection(transfer, *pc, state, pop);
	AMREX_ALWAYS_ASSERT(transfer.advance(*pc, state, dt, 2 * dt).empty());
	const auto final = transfer.checkpoint();
	const auto mass = final["remaining_g"].as<std::vector<double>>();
	AMREX_ALWAYS_ASSERT(disk::detail::validParticles(*pc, pop, mass));
	const auto lost = outside(final, openZ);
	if (openZ) {
		// The synthetic catalogue deliberately overlaps both faces.
		const auto edges = final["outside_g"].as<std::array<double, 6>>();
		require(edges[0] > 0. && edges[3] > 0., "expected both z edges to receive ejecta");
	}
	double total = 0.;
	for (std::size_t i = 0; i < mass.size(); ++i) {
		const double debit = pop.rows()[i][3] - mass[i];
		AMREX_ALWAYS_ASSERT(std::abs(debit / pop.rows()[i][4] - 3. / 32) < 1.e-11);
		total += debit;
	}
	AMREX_ALWAYS_ASSERT(std::abs((state.sum(DiskHydro::nvar_ - 1) * volume + lost[0]) / total - 1.) < 1.e-12);
	for (const int offset : {0, 6, 8}) {
		AMREX_ALWAYS_ASSERT(std::abs((state.sum(DiskHydro::scalar0_index + offset) * volume + lost[1]) / total - 1. / 6) < 1.e-11);
		AMREX_ALWAYS_ASSERT(std::abs((state.sum(DiskHydro::scalar0_index + offset + 1) * volume + lost[2]) / total - 1. / 16) < 1.e-11);
	}
	if (dump) {
		save(meta, transfer, "final.yaml");
		amrex::VisMF::Write(state, "final");
	}
	amrex::Print() << "AGB deposition and debit checks passed for " << mass.size() << " sources\n";
	return 0;
}
