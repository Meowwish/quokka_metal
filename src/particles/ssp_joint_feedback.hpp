// SPDX-License-Identifier: MIT
#ifndef SSP_JOINT_FEEDBACK_HPP_
#define SSP_JOINT_FEEDBACK_HPP_

/// \file ssp_joint_feedback.hpp
/// \brief One collective transaction for a fixed disk with optional AGB winds and prescribed Ia and NSM lists.
#include "particles/prescribed_event_deposition.hpp"
#include "particles/ssp_agb_schedule.hpp"

namespace quokka::fixed_disk
{
// The AGB ledger measures only the continuous component. Its inventory includes all previous
// events. Replay the sorted events when restoring, never when committing a new step.
template <class Problem> class JointTransfer
{
	using Wind = AGBTransfer<Problem, true>;
	using Hydro = HydroSystem<Problem>;
	static constexpr int nIso = Wind::nIso;
	static constexpr auto schema = "fixed-joint-v2";

      public:
	// The catalogue and, if supplied, the external response must outlive this object.
	JointTransfer(Population const &pop, ssp_response::DeviceTable const *table) : pop_(pop), table_(table) {}
	// Patterns are ordered Ia, NSM. An empty pattern tracks only the event mass and leaves both
	// isotope blocks (total and channel) untouched. This does not assign zero yield to missing data.
	[[nodiscard]] auto initialize(Particles &pc, std::vector<std::string> const &layout, std::array<EventPattern, 2> const &patterns,
				      std::string const &survival, std::array<double, 4> const &wind, double cap, double now, YAML::Node const *saved = nullptr)
	    -> std::string
	{
		const bool agb = table_ != nullptr;
		const bool compatible = layout.size() == nIso && validIsotopeNames(layout) &&
					std::ranges::all_of(patterns, [&](EventPattern const &p) { return p.names.empty() || p.names == layout; });
		if (!detail::allValid(!ready_ && compatible && !pop_.get().rows().empty()) || !detail::sameText(YAML::Dump(YAML::Node(layout))) ||
		    !detail::sameText(agb ? "AGB" : "off") || !detail::sameText(saved != nullptr ? "restart" : "new")) {
			return "invalid joint configuration";
		}
		YAML::Node state;
		double committed = 0.;
		if (saved != nullptr) {
			bool valid = false;
			try {
				state = YAML::Clone(*saved);
				valid = state["schema"].as<std::string>() == schema && state["agb"].as<bool>() == agb;
				if (agb) {
					committed = state["wind"]["model"]["elapsed_s"].as<double>();
				}
			} catch (YAML::Exception const &) {
				valid = false;
			}
			if (!detail::allValid(valid)) {
				return "invalid joint checkpoint";
			}
		}
		JointTransfer next(pop_.get(), table_);
		next.layout_ = layout;
		std::vector<double> prior(pop_.get().rows().size());
		std::string error;
		for (std::size_t k = 0; k < patterns.size(); ++k) {
			auto const eventRecord = state[channels[k]];
			auto &plan = next.events_[k];
			error = plan.initialize(pop_.get(), pc.Geom(0), patterns[k], now, saved != nullptr ? &eventRecord : nullptr,
						k == 0 ? EventSelection::snia : EventSelection::nsm);
			if (!error.empty()) {
				return error;
			}
			if (!plan.channel().empty() && (plan.channel() != channels[k] || plan.tracer() != (k == 0 ? 6 * nIso + 1 : 7 * nIso + 2))) {
				return "invalid manual tracer slot";
			}
			auto replay = plan.replay();
			next.record(k, replay);
			for (auto const &[row, mass] : replay.debit) {
				prior[row] += mass;
			}
		}
		if (agb) {
			auto const schedule = state["schedule"];
			error = next.schedule_.initialize(now, committed, cap, saved != nullptr ? &schedule : nullptr);
			if (!error.empty()) {
				return error;
			}
			next.wind_ = std::make_unique<Wind>(pop_, std::cref(*table_));
			next.wind_->prior_ = std::move(prior);
			auto const record = state["wind"];
			error = next.wind_->initialize(pc, layout, survival, wind, committed, saved != nullptr ? &record : nullptr);
			if (!error.empty()) {
				return error;
			}
		} else {
			auto const &rows = pop_.get().rows();
			std::vector<double> initial;
			initial.reserve(rows.size());
			for (auto const &row : rows) {
				initial.push_back(row[3]);
			}
			if (!detail::validParticles(pc, pop_.get(), initial)) {
				return "invalid initial event particles";
			}
			next.only_ = initial;
			if (saved != nullptr) {
				bool valid = true;
				try {
					next.only_ = state["remaining_g"].as<std::vector<double>>();
					valid = next.only_.size() == rows.size() && state["balance_hash"].as<std::uint64_t>() == detail::massHash(next.only_);
				} catch (YAML::Exception const &) {
					valid = false;
				}
				for (std::size_t i = 0; valid && i < rows.size(); ++i) {
					valid = next.only_[i] >= 0. && next.only_[i] <= initial[i] &&
						std::abs((initial[i] - next.only_[i]) - prior[i]) <= 1.e-10 * initial[i];
				}
				if (!detail::allValid(valid) || !detail::sameText(std::to_string(detail::massHash(next.only_)))) {
					return "invalid event balances";
				}
			}
		}
		next.geometry_ = pc.Geom(0);
		next.ready_ = true;
		if (saved != nullptr && !detail::allValid(YAML::Dump(*saved) == YAML::Dump(next.checkpoint()))) {
			return "damaged joint ledger";
		}
		if (saved != nullptr) {
			Wind::Kernels::updateParticles(pc, next.remaining(), true);
		}
		*this = std::move(next);
		return {};
	}

	[[nodiscard]] auto checkpoint() const -> YAML::Node
	{
		YAML::Node state;
		if (!ready_) {
			return state;
		}
		state["schema"] = schema;
		state["layout"] = layout_;
		for (std::size_t k = 0; k < events_.size(); ++k) {
			state[channels[k]] = events_[k].checkpoint();
		}
		state["released"] = released_;
		state["lower"] = lower_;
		state["upper"] = upper_;
		state["agb"] = wind_ != nullptr;
		if (wind_) {
			state["wind"] = wind_->checkpoint();
			state["schedule"] = schedule_.checkpoint();
		} else {
			state["remaining_g"] = only_;
			state["balance_hash"] = detail::massHash(only_);
		}
		return state;
	}
	[[nodiscard]] auto remaining() const -> std::vector<double> const & { return wind_ ? wind_->balance_ : only_; }

	[[nodiscard]] auto advance(Particles &pc, amrex::MultiFab &gas, double begin, double end, bool final) -> std::string
	{
		auto const &g = pc.Geom(0);
		bool sameMesh = ready_ && g.Domain() == geometry_.Domain();
		for (int d = 0; d < 3; ++d) {
			sameMesh =
			    sameMesh && g.ProbLo(d) == geometry_.ProbLo(d) && g.ProbHi(d) == geometry_.ProbHi(d) && g.isPeriodic(d) == geometry_.isPeriodic(d);
		}
		if (!detail::allValid(sameMesh && gas.nComp() == Hydro::nvar_ && gas.boxArray() == pc.ParticleBoxArray(0) &&
				      gas.DistributionMap() == pc.ParticleDistributionMap(0))) {
			return "invalid joint mesh";
		}
		amrex::MultiFab candidate(gas.boxArray(), gas.DistributionMap(), gas.nComp(), 0);
		amrex::MultiFab::Copy(candidate, gas, 0, 0, gas.nComp(), 0);
		auto schedule = schedule_;
		std::unique_ptr<Wind> staged;
		auto inventory = only_;
		if (wind_) {
			staged = std::make_unique<Wind>(pop_, std::cref(*table_));
			staged->model_ = std::make_unique<AGBLedger>(*wind_->model_);
			staged->balance_ = wind_->balance_;
			staged->prior_ = wind_->prior_;
			staged->outside_ = wind_->outside_;
			staged->wind_ = wind_->wind_;
			staged->policy_ = wind_->policy_;
			auto error = schedule.advance(*staged, pc, candidate, begin, end, final);
			if (!error.empty()) {
				return error;
			}
		} else if (!detail::validParticles(pc, pop_.get(), inventory) || !detail::allValid(pc.OK())) {
			return "invalid event particles";
		}
		auto &balance = staged ? staged->balance_ : inventory;
		// Stage in a fixed order. The second list sees all proposed debits, including pending wind reservations.
		auto plans = events_;
		std::array<EventBatch, 2> batches{};
		for (std::size_t k = 0; k < plans.size(); ++k) {
			auto &plan = plans[k];
			auto &batch = batches[k];
			auto error = plan.advance(begin, end, balance, batch);
			if (!error.empty()) {
				return error;
			}
			for (auto const &[row, mass] : batch.debit) {
				balance[row] -= mass;
				if (staged) {
					if (schedule.pending() && balance[row] < staged->reserved_[row]) {
						return "event spends pending AGB mass";
					}
					staged->prior_[row] += mass;
				}
			}
			if (batch.count > 0) {
				const auto inv = pc.Geom(0).InvCellSizeArray();
				error = addEvents<Problem>(candidate, batch, plan, inv[0] * inv[1] * inv[2]);
				if (!error.empty()) {
					return error;
				}
			}
		}
		if (staged && !staged->compatible(balance, *staged->model_)) {
			return "inconsistent combined debit";
		}
		// Publish only after every rank has accepted all enabled components.
		Wind::Kernels::updateParticles(pc, balance, true);
		amrex::MultiFab::Copy(gas, candidate, 0, 0, gas.nComp(), 0);
		for (std::size_t k = 0; k < batches.size(); ++k) {
			record(k, batches[k]);
		}
		only_.swap(inventory);
		wind_.swap(staged);
		schedule_ = schedule;
		events_ = std::move(plans);
		return {};
	}

      private:
	static constexpr std::array<char const *, 2> channels{"old_snia", "old_nsm"};
	void record(std::size_t k, EventBatch const &batch)
	{
		for (std::size_t c = 0; c < batch.released.size(); ++c) {
			released_[k][c] += batch.released[c];
			lower_[k][c] += batch.lower[c];
			upper_[k][c] += batch.upper[c];
		}
	}
	std::reference_wrapper<Population const> pop_;
	ssp_response::DeviceTable const *table_;
	std::unique_ptr<Wind> wind_;
	AGBSchedule schedule_;
	std::array<EventPlan, 2> events_;
	amrex::Geometry geometry_;
	std::array<EventAmounts, 2> released_{};
	std::array<EventAmounts, 2> lower_{};
	std::array<EventAmounts, 2> upper_{};
	std::vector<std::string> layout_;
	std::vector<double> only_;
	bool ready_{};
};
} // namespace quokka::fixed_disk
#endif
