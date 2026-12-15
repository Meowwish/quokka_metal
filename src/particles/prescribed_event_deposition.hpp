// SPDX-License-Identifier: MIT
#ifndef PRESCRIBED_EVENT_DEPOSITION_HPP_
#define PRESCRIBED_EVENT_DEPOSITION_HPP_

/// \file prescribed_event_deposition.hpp
/// \brief Add one prepared Ia or NSM batch to a staged copy of the gas.
///
/// Every rank holds the same quantized cells. The rank that owns a cell adds it once. Mass, the three momenta and the
/// total energy are added as given. The internal energy then follows from conservation, so mixing with moving gas heats
/// it. Quantization can leave a small negative change where no thermal energy is given. A larger loss is rejected,
/// never clipped. Only the candidate is written; on any error the caller discards it.
///
/// The first 5n+1 scalars are the fixed AGB layout. Ia and NSM then each have n isotopes and a mass tracer.
/// Each batch adds to the total isotope fields and its own block only.

#include "AMReX_GpuContainers.H"
#include "AMReX_MultiFab.H"
#include "hydro/hydro_system.hpp"
#include "particles/prescribed_event_plan.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <format>
#include <numbers>
#include <string>
#include <vector>

namespace quokka::fixed_disk
{
/// Collective. invVol is the inverse cell volume [cm^-3]. Returns the same message on every rank, or empty.
template <class Problem> [[nodiscard]] auto addEvents(amrex::MultiFab &candidate, EventBatch const &batch, EventPlan const &plan, double invVol) -> std::string
{
	using Hydro = HydroSystem<Problem>;
	constexpr int first = Hydro::scalar0_index;
	constexpr int nIso = (Physics_Traits<Problem>::numPassiveScalars - 3) / 7;
	constexpr int width = 6 + nIso;
	static_assert(AMREX_SPACEDIM == 3 && !Physics_Traits<Problem>::is_mhd_enabled && nIso > 0 && first + 7 * nIso + 3 == Hydro::nvar_);
	const int tracer = first + plan.tracer();
	const auto count = batch.cells.size();
	std::string shape = std::format("{} {} {:a}", count, batch.count, invVol);
	for (const double x : batch.released) {
		shape += std::format(" {:a}", x);
	}
	if (!detail::sameText(shape)) {
		return "event batch differs across ranks";
	}

	// Host checks on the replicated batch. Classify every amount before comparing it.
	const bool isotopes = plan.isotopeCount() == nIso;
	bool ok = candidate.nComp() == Hydro::nvar_ && std::isfinite(invVol) && invVol > 0. &&
		  ((plan.channel() == "old_snia" && plan.tracer() == 6 * nIso + 1) || (plan.channel() == "old_nsm" && plan.tracer() == 7 * nIso + 2)) &&
		  (isotopes || plan.isotopeCount() == 0) && (count == 0 || batch.count > 0) && count <= INT_MAX;
	EventAmounts sum{};
	const auto &unit = plan.quanta();
	const auto take = [&](EventAmounts const &a) {
		ok = ok && std::ranges::all_of(a, [](double x) { return std::isfinite(x); }) && a[0] >= 0. && a[5] >= 0.;
	};
	for (auto const &[cell, a] : batch.cells) {
		take(a);
		for (int c = 0; ok && c < 6; ++c) {
			sum[c] += a[c];
		}
	}
	take(batch.lower);
	take(batch.upper);
	// Multiples of one quantum below 2^52 units add exactly in any order.
	for (int c = 0; ok && c < 6; ++c) {
		ok = sum[c] + batch.lower[c] + batch.upper[c] == batch.released[c];
	}
	if (!detail::allValid(ok)) {
		return "invalid event batch, layout or volume";
	}

	std::vector<int> index;
	std::vector<double> data;
	index.reserve(3 * count);
	data.reserve(width * count);
	for (auto const &[cell, a] : batch.cells) {
		index.insert(index.end(), cell.begin(), cell.end());
		for (const double x : a) {
			data.push_back(x * invVol);
		}
		for (int j = 0; j < nIso; ++j) {
			data.push_back(isotopes ? plan.isotopeMass(a, j) * invVol : 0.);
		}
	}
	// Bound of the change of internal energy caused by rounding, per unit volume: up to batch.count half quanta in each
	// of total energy, three momenta and mass, times 2: n (L_E + sqrt(3) |v| L_p + |v|^2 L_m / 2).
	const auto n = static_cast<double>(batch.count) * invVol;
	const double slackE = n * (unit[4] + unit[5]);
	const double slackP = n * std::numbers::sqrt3 * std::max({unit[1], unit[2], unit[3]});
	const double slackM = 0.5 * n * unit[0];

	amrex::Gpu::DeviceVector<int> cells(index.size());
	amrex::Gpu::DeviceVector<double> amounts(data.size());
	amrex::Gpu::DeviceVector<int> hits(count, 0);
	constexpr int tracked = 2 + 2 * nIso;
	amrex::Gpu::DeviceVector<double> errors(tracked * count, 0.);
	amrex::Gpu::copy(amrex::Gpu::hostToDevice, index.begin(), index.end(), cells.begin());
	amrex::Gpu::copy(amrex::Gpu::hostToDevice, data.begin(), data.end(), amounts.begin());
	const auto *cell = cells.data();
	const auto *amount = amounts.data();
	auto *hit = hits.data();
	auto *error = errors.data();
	amrex::Gpu::DeviceScalar<int> failure(0);
	auto *bad = failure.dataPtr();
	for (amrex::MFIter mfi(candidate); mfi.isValid(); ++mfi) {
		const amrex::Box box = mfi.validbox();
		const auto u = candidate.array(mfi);
		amrex::ParallelFor(static_cast<int>(count), [=] AMREX_GPU_DEVICE(int i) noexcept {
			const auto base = 3 * static_cast<std::ptrdiff_t>(i);
			const amrex::IntVect iv(cell[base], cell[base + 1], cell[base + 2]);
			if (!box.contains(iv)) {
				return;
			}
			amrex::Gpu::Atomic::AddNoRet(&hit[i], 1);
			const double *a = amount + static_cast<std::ptrdiff_t>(width) * i;
			const double rho = u(iv, Hydro::density_index);
			if (!(rho > 0.) || !(u(iv, Hydro::internalEnergy_index) > 0.)) {
				amrex::Gpu::Atomic::Max(bad, 1);
				return;
			}
			const double dm = a[0];
			const double rhoNew = rho + dm;
			// Kinetic energy change in a form without the cancellation of p^2/2rho against itself.
			double heat = a[4];
			double v2 = 0.;
			for (int d = 0; d < 3; ++d) {
				const double p = u(iv, Hydro::x1Momentum_index + d);
				const double oldVelocity = p / rho;
				const double v = (p + a[d + 1]) / rhoNew;
				heat -= 0.5 * ((oldVelocity + v) * a[d + 1] - dm * oldVelocity * v);
				v2 += v * v;
			}
			const double speed = std::sqrt(v2);
			if (heat - a[5] < -(slackE + slackP * speed + slackM * v2)) {
				amrex::Gpu::Atomic::Max(bad, 2);
				return;
			}
			const double trace = u(iv, tracer);
			u(iv, Hydro::density_index) = rhoNew;
			u(iv, tracer) = trace + dm;
			error[tracked * static_cast<std::ptrdiff_t>(i)] = std::abs((rhoNew - rho) - dm);
			error[tracked * static_cast<std::ptrdiff_t>(i) + 1] = std::abs((u(iv, tracer) - trace) - dm);
			for (int d = 0; d < 3; ++d) {
				u(iv, Hydro::x1Momentum_index + d) += a[1 + d];
			}
			u(iv, Hydro::energy_index) += a[4];
			u(iv, Hydro::internalEnergy_index) += heat;
			for (int j = 0; j < nIso; ++j) {
				for (int block = 0; block < 2; ++block) {
					auto &field = u(iv, (block == 0 ? first : tracer - nIso) + j);
					const double old = field;
					field += a[6 + j];
					error[tracked * static_cast<std::ptrdiff_t>(i) + 2 + 2 * static_cast<std::ptrdiff_t>(j) + block] =
					    std::abs((field - old) - a[6 + j]);
				}
			}
			bool valid = u(iv, Hydro::density_index) > 0. && u(iv, Hydro::internalEnergy_index) > 0.;
			for (int c = 0; c < Hydro::nvar_; ++c) {
				valid = valid && amrex::Math::isfinite(u(iv, c));
			}
			if (!valid) {
				amrex::Gpu::Atomic::Max(bad, 1);
			}
		});
	}
	amrex::Gpu::streamSynchronize();

	// Collective verdict: each cell written exactly once over all ranks, valid gas, resolved increments.
	std::vector<int> covered(count);
	std::vector<double> rounding(tracked * count);
	amrex::Gpu::copy(amrex::Gpu::deviceToHost, hits.begin(), hits.end(), covered.begin());
	amrex::Gpu::copy(amrex::Gpu::deviceToHost, errors.begin(), errors.end(), rounding.begin());
	int code = failure.dataValue();
	amrex::ParallelDescriptor::ReduceIntMax(code);
	if (count > 0) {
		amrex::ParallelDescriptor::ReduceIntSum(covered.data(), static_cast<int>(count));
	}
	std::array<double, tracked> lost{};
	for (std::size_t i = 0; i < count; ++i) {
		for (int c = 0; c < tracked; ++c) {
			lost[c] += rounding[tracked * i + c];
		}
	}
	amrex::ParallelDescriptor::ReduceRealSum(lost.data(), tracked);
	if (code == 1) {
		return "invalid gas after event deposition";
	}
	if (code == 2) {
		return "event deposition removes internal energy beyond rounding";
	}
	if (!std::ranges::all_of(covered, [](int h) { return h == 1; })) {
		return "event cells not covered exactly once";
	}
	// As for AGB: the absolute rounding of the density and tracer updates is bounded against the deposited mass.
	const double injected = sum[0] * invVol;
	if (!(lost[0] <= 1.e-9 * injected) || !(lost[1] <= 1.e-9 * injected)) {
		return "unresolved event mass increment";
	}
	for (int j = 0; isotopes && j < nIso; ++j) {
		const double tolerance = 1.e-9 * plan.isotopeMass(sum, j) * invVol;
		if (!(lost[2 + 2 * j] <= tolerance && lost[3 + 2 * j] <= tolerance)) {
			return "unresolved event isotope increment";
		}
	}
	return {};
}
} // namespace quokka::fixed_disk
#endif
