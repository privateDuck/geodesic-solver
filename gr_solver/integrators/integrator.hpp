#pragma once
#ifndef GEODESIC_INTEGRATOR_HPP
#define GEODESIC_INTEGRATOR_HPP

#include "../core/types.hpp"
#include "../core/hamiltonian.hpp"
#include "../core/metric.hpp"
#include <vector>
#include <functional>

namespace grs {
    struct IntegratorConfig {
        Real step_size            = 1e-3;
        Real min_step_size        = 1e-6;
        Real max_step_size        = 1.0;
        Real abs_tolerance        = 1e-10;
        Real rel_tolerance        = 1e-10;
        std::size_t max_steps     = 1'000'000;
        bool adaptive_step        = true;
        std::size_t renormalize_every = 50; // mass shell proj interval
    };

    struct IntegrationResult {
        std::vector<Real> lambda;         // affine parameter samples
        std::vector<PhaseState> states;   // phase-space samples, same length as lambda
        bool converged = false;
        std::size_t steps_taken = 0;
        Real max_hamiltonian_drift = 0;   // max |H - H_expected| observed
    };

    // Caller-supplied early-termination check, e.g. "hit event horizon",
    // "left visualization bounding box", "reached wall-clock budget" for
    // interactive scrubbing in the scene editor.
    using StopCondition = std::function<bool(const PhaseState&, Real lambda)>;

    class IGeodesicIntegrator {
    public:
        virtual ~IGeodesicIntegrator() = default;

        virtual IntegrationResult integrate(
            const IMetric& metric,
            const PhaseState& initial,
            ParticleClass cls,
            Real lambda_max,
            const IntegratorConfig& config,
            const StopCondition& stop = nullptr) const = 0;

        virtual std::string name() const = 0;
    };

    // Implicit midpoint rule. Symplectic, handles non-separable H,
    // unconditionally stable.
    // Each step solves a nonlinear system via Newton iteration.
    // Preferred for accurate and/or long duration trajectories.
    class ImplicitMidpointIntegrator final : public IGeodesicIntegrator {
    public:
        struct NewtonConfig {
            std::size_t max_iterations = 20;
            Real convergence_tol = 1e-12;
        };
        explicit ImplicitMidpointIntegrator(const NewtonConfig newton_cfg) : newton_cfg_(newton_cfg) {}

        IntegrationResult integrate(const IMetric&, const PhaseState&, ParticleClass,
                                     Real, const IntegratorConfig&, const StopCondition&) const override;
        std::string name() const override { return "ImplicitMidpoint"; }

    private:
        NewtonConfig newton_cfg_;
    };

    // Adaptive embedded Runge-Kutta (Dormand-Prince 4/5). Non symplectic;
    // uses the Hamiltonian constraint value as an additional error signal
    // alongside the embedded error estimate. Preferred for interactive /
    // exploratory use
    class AdaptiveRK45Integrator final : public IGeodesicIntegrator {
    public:
        IntegrationResult integrate(const IMetric&, const PhaseState&, ParticleClass,
                                     Real, const IntegratorConfig&, const StopCondition&) const override;
        std::string name() const override { return "AdaptiveRK45"; }
    };
}

#endif //GEODESIC_INTEGRATOR_HPP