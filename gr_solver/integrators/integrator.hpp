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

        IntegrationResult integrate(const IMetric& metric, const PhaseState& init_state, ParticleClass cls,
                                     Real lamda_max, const IntegratorConfig& conf, const StopCondition& cond) const override
        {
            // Steps
            // 1. Initial guess y(n+1) = y(n) + h * f(tn,yn)
            // 2. Midpoint time tmid = tn + h/2
            // 3. Midpoint state ymid = y(n) + y(n+1) / 2
            // 4. f_mid = f(tmid, ymid)
            // 5. new y(n+1) = y(n) + h * f_mid
            // 6. Check convergence |new_y(n+1) - y(n+1)| < tolerance or max_iter reached
            // 7. Set y(n+1) = new_y(n+1) and t = t + h

            const Real step_size = conf.step_size;
            Tensor1R x = init_state.x, p = init_state.p; // y
            Tensor1R x1 = x, p1 = p; // y(n+1)
            Real lambda = 0.0;
            Real init_H = hamiltonian_value(differentiate(x, metric), p);
            int integral_steps = 0;

            IntegrationResult result;
            result.states.resize(conf.max_steps);
            result.lambda.resize(conf.max_steps);

            while (true) {
                // main integral
                // 1
                const auto jet = differentiate(x, metric);
                const auto phase_derive = hamiltonian_rhs(jet, p);
                x1 = x + step_size * phase_derive.dx;
                p1 = p + step_size * phase_derive.dp;

                for (int i = 0; i < newton_cfg_.max_iterations; ++i)
                {
                    // 2
                    // Real lambda_mid = lambda + step_size * 0.5;
                    // 3
                    Tensor1R x_mid = 0.5 * (x + x1);
                    Tensor1R p_mid = 0.5 * (p + p1);
                    // 4
                    const auto jet_mid = differentiate(x_mid, metric);
                    const auto pd_mid = hamiltonian_rhs(jet_mid, p_mid);
                    // 5
                    Tensor1R x_new = x + step_size * pd_mid.dx;
                    Tensor1R p_new = p + step_size * pd_mid.dp;
                    // 6
                    Real diff_x = Fastor::norm(x_new - x1) + Fastor::norm(p_new - p1);
                    if (diff_x < newton_cfg_.convergence_tol || i == newton_cfg_.max_iterations - 1) {
                        x = x_new;
                        p = p_new;
                        lambda += step_size;
                        break;
                    }
                }

                if (conf.renormalize_every > 0 && integral_steps % conf.renormalize_every == 0) {
                    const auto met_jet = differentiate(x, metric);
                    p = renormalize_momentum(met_jet, p, cls, 1.0);
                }

                result.lambda[integral_steps] = lambda;
                result.states[integral_steps] = PhaseState{x, p};
                result.max_hamiltonian_drift = std::max(result.max_hamiltonian_drift, std::abs(hamiltonian_value(jet, p) - init_H));

                ++integral_steps;
                if (integral_steps >= conf.max_steps ||
                    lambda > conf.max_step_size ||
                    lambda > lamda_max ||
                    (cond && cond(PhaseState{x, p}, lambda))) {
                    result.steps_taken = integral_steps;
                    result.converged = (integral_steps < conf.max_steps && lambda <= lamda_max);
                    break;
                }
            }
            return result;
        }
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