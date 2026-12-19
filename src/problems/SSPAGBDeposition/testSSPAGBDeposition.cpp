// SPDX-License-Identifier: MIT
/// \file testSSPAGBDeposition.cpp
/// \brief Check a single source and its matching mass debit.
#include "QuokkaSimulation.hpp"
#include "particles/ssp_agb_deposition.hpp"

namespace
{
namespace disk = quokka::fixed_disk;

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
} // namespace

auto problem_main() -> int
{
	checkKernel();
	return 0;
}
