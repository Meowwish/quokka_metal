// SPDX-License-Identifier: MIT
#ifndef PRESCRIBED_EVENT_PLAN_HPP_
#define PRESCRIBED_EVENT_PLAN_HPP_

/// \file prescribed_event_plan.hpp
/// \brief Prepare a small prescribed Ia or NSM list on the replicated fixed disk catalogue.
/// The caller stages a copy of the clock along with the proposed mesh and inventory changes.

#include "particles/particle_chemical_yield.hpp"
#include "particles/particle_deposition.hpp"
#include "particles/prescribed_event_list.hpp"
#include "particles/ssp_agb_ledger.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <vector>

namespace quokka::fixed_disk
{
// Integrated amounts in CGS, before division by cell volume. The last two entries are
// total energy (including bulk motion) and the explicitly specified thermal energy.
using EventAmounts = std::array<double, 6>;
using EventCell = std::array<int, 3>;
// Match the young yield lookup for uniqueness only. Preserve spelling and order in checkpoints.
inline auto validIsotopeNames(std::vector<std::string> const &names) -> bool
{
	std::set<std::string> unique;
	for (auto const &name : names) {
		if (name.empty() || !unique.insert(ChemicalYieldLookup::lowercase(name)).second) {
			return false;
		}
	}
	return true;
}

// The selected subset is never renormalized. Empty vectors request only the channel tracer.
struct EventPattern {
	std::vector<std::string> names;
	std::vector<double> fractions;
	std::string provenance;
	[[nodiscard]] auto valid() const -> bool
	{
		if (names.size() != fractions.size() || (!names.empty() && provenance.empty()) || !validIsotopeNames(names)) {
			return false;
		}
		double total = 0.;
		for (const double f : fractions) {
			if (!std::isfinite(f) || f < 0. || f > 1.) {
				return false;
			}
			total += f;
		}
		return total <= 1.;
	}
};
struct EventBatch {
	std::map<EventCell, EventAmounts> cells;
	EventAmounts lower{}, upper{}, released{};
	std::map<std::size_t, double> debit; // grams per catalogue row, including both exterior parts
	std::size_t first{}, count{};
};

namespace detail
{
inline constexpr int side = 2 * SN_stencil_size + 1;
inline constexpr int points = side * side * side;

inline auto eventWeights() -> std::array<double, points>
{
	std::array<double, points> weights{};
	amrex::Gpu::DeviceVector<double> buffer(points);
	auto *w = buffer.data();
	amrex::ParallelFor(points, [=] AMREX_GPU_DEVICE(int k) noexcept {
		w[k] = stencil_weights_gpu[std::abs(k % side - SN_stencil_size)][std::abs(k / side % side - SN_stencil_size)]
					  [std::abs(k / (side * side) - SN_stencil_size)];
	});
	amrex::Gpu::copy(amrex::Gpu::deviceToHost, buffer.begin(), buffer.end(), weights.begin());
	const double total = std::accumulate(weights.begin(), weights.end(), 0.);
	for (auto &x : weights) {
		x /= total;
	}
	return weights;
}

inline auto eventAmounts(ManualEvent const &e) -> EventAmounts
{
	return {e.mass, e.mass * e.vx, e.mass * e.vy, e.mass * e.vz, e.thermal + 0.5 * e.mass * (e.vx * e.vx + e.vy * e.vy + e.vz * e.vz), e.thermal};
}
} // namespace detail

class EventPlan
{
      public:
	// A clock is bound to the original catalogue, geometry, complete list and the caller's
	// isotope layout. The latter is part of restart identity even when only a tracer is used.
	[[nodiscard]] auto initialize(Population const &pop, amrex::Geometry const &geom, EventPattern const &layout, double now,
				      YAML::Node const *saved = nullptr, EventSelection selection = EventSelection::single) -> std::string
	{
		EventPlan next;
		auto error = readEventList(pop.rows().size(), next.list_, selection);
		if (!detail::allValid(error.empty())) {
			return error.empty() ? "invalid event list on another rank" : error;
		}
		auto const &box = geom.Domain();
		auto const dx = geom.CellSizeArray();
		const bool valid = !ready_ && box.smallEnd() == amrex::IntVect(0) && box.length().min() >= detail::side && geom.isPeriodic(0) &&
				   geom.isPeriodic(1) && std::abs(dx[0] - dx[1]) <= 1.e-14 * dx[0] && std::abs(dx[1] - dx[2]) <= 1.e-14 * dx[0] && dx[0] > 0. &&
				   std::isfinite(now) && now >= 0. && (saved != nullptr || now == 0.) && next.list_.events.size() <= 2048;
		if (!detail::allValid(valid)) {
			return "invalid event geometry, list size or clock";
		}
		if (!detail::allValid(layout.valid())) {
			return "invalid event isotope pattern";
		}
		next.periodicZ_ = geom.isPeriodic(2);
		next.sources_ = pop.rows().size();
		next.now_ = now;
		YAML::Node id;
		id["schema"] = "fixed-events-sn3-q40-v1";
		id["catalogue"] = pop.checksum();
		next.fractions_ = layout.fractions;
		id["isotopes"] = layout.names;
		id["fractions"] = layout.fractions;
		id["provenance"] = layout.provenance;
		id["list"] = YAML::Load(next.list_.identity);
		id["periodic_z"] = next.periodicZ_;
		for (int d = 0; d < 3; ++d) {
			next.shape_[d] = box.length(d);
			id["lo"].push_back(geom.ProbLo(d));
			id["hi"].push_back(geom.ProbHi(d));
		}
		id["cells"] = next.shape_;
		if (!detail::sameText(YAML::Dump(id)) || !detail::sameText(saved == nullptr ? "new" : "restart")) {
			return "event configuration differs across ranks";
		}
		next.weights_ = detail::eventWeights();
		error = next.compile(geom);
		if (!detail::allValid(error.empty())) {
			return error.empty() ? "invalid event on another rank" : error;
		}
		id["quantum"] = next.quantum_;
		next.identity_ = YAML::Dump(id);
		if (saved != nullptr && !detail::allValid(next.restore(*saved))) {
			return "incompatible event checkpoint";
		}
		if (!detail::sameText(YAML::Dump(next.checkpoint()))) {
			return "event restart differs across ranks";
		}
		next.ready_ = true;
		*this = std::move(next);
		return {};
	}

	[[nodiscard]] auto checkpoint() const -> YAML::Node
	{
		YAML::Node node;
		node["identity"] = YAML::Load(identity_);
		node["elapsed_s"] = now_;
		node["applied_s"] = applied_;
		// yaml-cpp loads an empty sequence in flow style. Keep its dump stable before the first event.
		if (applied_.empty()) {
			node["applied_s"].SetStyle(YAML::EmitterStyle::Flow);
		}
		std::uint64_t hash = 14695981039346656037ULL;
		for (const auto t : applied_) {
			hash = (hash ^ std::bit_cast<std::uint64_t>(t)) * 1099511628211ULL;
		}
		node["applied_checksum"] = hash;
		return node;
	}
	[[nodiscard]] auto events() const -> std::vector<ManualEvent> const & { return list_.events; }
	[[nodiscard]] auto channel() const -> std::string const & { return list_.channel; }
	[[nodiscard]] auto isotopeMass(EventAmounts const &part, std::size_t j) const -> double { return part[0] * fractions_.at(j); }
	// Reconstruct the complete event budget once on restart, independently of step boundaries.
	[[nodiscard]] auto replay() const -> EventBatch
	{
		EventBatch total;
		for (std::size_t i = 0; i < applied_.size(); ++i) {
			distribute(i, total);
		}
		total.count = applied_.size();
		return total;
	}
	[[nodiscard]] auto quanta() const -> EventAmounts const & { return quantum_; }
	[[nodiscard]] auto isotopeCount() const -> std::size_t { return fractions_.size(); }
	[[nodiscard]] auto tracer() const -> int { return list_.tracer; }

	// The caller supplies the inventory available AFTER any other proposed debit.
	// No live particle, grid or ledger is written by this operation.
	[[nodiscard]] auto advance(double begin, double end, std::vector<double> const &available, EventBatch &out) -> std::string
	{
		double reference = end;
		amrex::ParallelDescriptor::Bcast(&reference, 1);
		if (!detail::allValid(ready_ && available.size() == sources_ && begin == now_ && end == reference && std::isfinite(end) && end > begin)) {
			return "invalid event step";
		}
		EventBatch batch;
		batch.first = applied_.size();
		auto i = batch.first;
		while (i < events().size() && events()[i].time <= end) {
			distribute(i, batch);
			++i;
		}
		// Only exchange participating rows. A rank may hold a stale but still sufficient inventory.
		std::vector<double> balances;
		balances.reserve(batch.debit.size());
		for (auto const &[row, amount] : batch.debit) {
			balances.push_back(available[row]);
		}
		if (!balances.empty()) {
			amrex::ParallelDescriptor::Bcast(balances.data(), balances.size());
		}
		bool ok = true;
		std::size_t index = 0;
		for (auto const &[row, amount] : batch.debit) {
			ok = ok && std::isfinite(available[row]) && balances[index] == available[row] && available[row] >= amount &&
			     available[row] - amount < available[row];
			++index;
		}
		if (!detail::allValid(ok)) {
			return "inconsistent, insufficient or unresolved parent mass";
		}
		batch.count = i - batch.first;
		applied_.resize(i, end);
		now_ = end;
		out = std::move(batch);
		return {};
	}

      private:
	[[nodiscard]] auto restore(YAML::Node const &saved) -> bool
	try {
		applied_ = saved["applied_s"].as<std::vector<double>>();
		if (applied_.size() > events().size()) {
			return false;
		}
		double last = 0.;
		for (std::size_t j = 0; j < events().size(); ++j) {
			const double t = events()[j].time;
			if ((t <= now_) != (j < applied_.size())) {
				return false;
			}
			if (t <= now_) {
				const double actual = applied_[j];
				if (!std::isfinite(actual) || actual < t || actual > now_ || (t <= last && last != actual)) {
					return false;
				}
				last = actual;
			}
		}
		return YAML::Dump(saved) == YAML::Dump(checkpoint());
	} catch (YAML::Exception const &) {
		return false;
	}

	[[nodiscard]] auto compile(amrex::Geometry const &geom) -> std::string
	{
		for (auto const &e : events()) {
			EventCell center{};
			const std::array pos{e.x, e.y, e.z};
			for (int d = 0; d < 3; ++d) {
				if (pos[d] < geom.ProbLo(d) || pos[d] >= geom.ProbHi(d)) {
					return "event outside domain";
				}
				center[d] = std::min(shape_[d] - 1, static_cast<int>((pos[d] - geom.ProbLo(d)) * geom.InvCellSize(d)));
			}
			centers_.push_back(center);
			const auto amount = detail::eventAmounts(e);
			for (int c = 0; c < 6; ++c) {
				quantum_[c] = std::max(quantum_[c], std::abs(amount[c]));
			}
		}
		// Fewer than 2^40 units per event before rounding. With at most 2048 events,
		// even sums of absolute values plus 343 half-unit roundoffs fit below 2^52.
		for (auto &q : quantum_) {
			if (q > 0.) {
				const int exponent = std::ilogb(q) + 1 - 40;
				if (exponent < std::numeric_limits<double>::min_exponent - 1 || exponent > std::numeric_limits<double>::max_exponent - 53) {
					return "unsupported event scale";
				}
				q = std::ldexp(1., exponent);
			}
		}
		for (std::size_t i = 0; i < events().size(); ++i) {
			EventBatch trial;
			distribute(i, trial);
			const auto expected = detail::eventAmounts(events()[i]);
			for (int c = 0; c < 6; ++c) {
				if (std::abs(trial.released[c] - expected[c]) > 1.e-6 * std::abs(expected[c])) {
					return "unresolved event component";
				}
			}
		}
		return {};
	}

	void distribute(std::size_t i, EventBatch &batch) const
	{
		const auto &e = events()[i];
		const auto amount = detail::eventAmounts(e);
		for (int k = 0; k < detail::points; ++k) {
			if (weights_[k] == 0.) {
				continue;
			}
			auto cell = centers_[i];
			int offset = k;
			for (int d = 0; d < 3; ++d) {
				cell[d] += offset % detail::side - SN_stencil_size;
				offset /= detail::side;
				if (d < 2 || periodicZ_) {
					if (cell[d] < 0) {
						cell[d] += shape_[d];
					}
					if (cell[d] >= shape_[d]) {
						cell[d] -= shape_[d];
					}
				}
			}
			const bool inside = cell[2] >= 0 && cell[2] < shape_[2];
			auto &outside = cell[2] < 0 ? batch.lower : batch.upper;
			auto &part = inside ? batch.cells[cell] : outside;
			for (int c = 0; c < 6; ++c) {
				const double q = quantum_[c];
				const double delta = q > 0. ? q * std::round(weights_[k] * amount[c] / q) : 0.;
				part[c] += delta;
				batch.released[c] += delta;
				if (c == 0) {
					batch.debit[static_cast<std::size_t>(e.source)] += delta;
				}
			}
		}
	}
	std::vector<double> fractions_;
	EventList list_;
	std::string identity_;
	std::array<double, detail::points> weights_{};
	std::vector<EventCell> centers_;
	EventCell shape_{};
	EventAmounts quantum_{};
	std::vector<double> applied_;
	std::size_t sources_{};
	double now_{};
	bool ready_{};
	bool periodicZ_{};
};
} // namespace quokka::fixed_disk
#endif
