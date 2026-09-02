#pragma once
#ifndef GEODESIC_DIFFERENTIATION_HPP
#define GEODESIC_DIFFERENTIATION_HPP
// Wraps Adept to turn IMetric::components(Vec4AD,...) into a full jet
// of value + first coordinate-derivatives, for both g and g^{-1}.
//
// THREADING CONTRACT: each MetricDifferentiator owns its own
// adept::Stack. Adept tracks, per thread, a single "current stack"
// pointer that all adouble arithmetic records onto -- so a Stack is
// inherently a single-thread resource. Consequences:
//
//   - MetricDifferentiator is non-copyable/non-movable and NOT
//     thread-safe. Construct one instance per thread (see
//     evaluate_threadsafe() below for the usual pattern with a thread
//     pool integrating many particle trajectories in parallel over a
//     shared, read-only IMetric).
//   - If a thread constructs/uses MORE THAN ONE MetricDifferentiator
//     (e.g. switching between metrics in a loop, or one differentiator
//     per particle on a single thread), each evaluate() call must
//     re-activate ITS OWN stack first, because constructing any other
//     adept::Stack on the same thread silently reassigns the
//     thread-local "current stack" pointer out from under you. This is
//     what the stack_.activate() call at the top of evaluate() is for.

#include "types.hpp"
#include "metric.hpp"

namespace grs {

    // Numeric 4x4 inverse (metric signature guarantees non-singularity away
    // from coordinate pathologies/horizons the caller must already avoid).
    Tensor2R invert_metric(const Tensor2R& g);

    // d(g^{-1}) = -(g^{-1}) dg (g^{-1}), applied per coordinate direction a.
    // Exposed separately so callers who already have dg (e.g. from a
    // closed-form derivative, bypassing AD entirely for performance-critical
    // metrics) can still get dg_inv cheaply.
    Tensor3<Real> propagate_inverse_derivative(const Tensor2R& g_inv, const Tensor3<Real>& dg);

    struct MetricJet {
        Tensor1R x;            // point of evaluation
        Tensor2R g;            // g_{mu nu}(x)
        Tensor2R g_inv;        // g^{mu nu}(x)
        Tensor3<Real> dg;      // dg[a](mu,nu) = d g_{mu nu} / d x^a
        Tensor3<Real> dg_inv;  // dg_inv[a](mu,nu) = d g^{mu nu} / d x^a
    };

    class MetricDifferentiator {
    public:
        explicit MetricDifferentiator(const IMetric& metric) : metric_(metric) {}

        // Full jet: g, g_inv, dg, dg_inv.
        // Consumed by hamiltonian_rhs() and christoffel_from_jet()
        MetricJet evaluate(const Tensor1R& x) const {
            MetricJet jet;
            jet.x = x;

            if (metric_.has_analytical_gradient()) {
                metric_.components(x, jet.g);
                metric_.gradient_components(x, jet.dg);
            }
            else {
                // Ensure THIS instance's stack is the one Adept records onto. See
                // the threading contract note above.
                /*stack_.activate();
                Tensor1AD x_ad;
                for (int a = 0; a < 4; ++a) x_ad(a) = x(a);

                // Clear the previous assignment step from the stack
                stack_.new_recording();
                Tensor2AD g_ad;
                metric_.components(x_ad, g_ad);

                // Register independent/dependent variables for the Jacobian
                // Requires Tensor storage to be contiguous row-major, so
                // &x_ad(0) / &g_ad(0,0) are valid starts of 4- and 16-element runs.
                stack_.independent(&x_ad(0), 4);
                stack_.dependent(&g_ad(0, 0), 16);

                // Compute the Jacobian dg/dx
                // Jacobian is (16 outputs) x (4 inputs). Forward mode costs one
                // sweep per INPUT direction; reverse mode costs one sweep per
                // OUTPUT. Since n_inputs(4) < n_outputs(16), forward is cheaper --
                // jacobian_forward() fills row-major:
                //   jac[output_index * n_inputs + input_index]
                Real jac[16 * 4];
                stack_.jacobian_forward(jac);

                for (int mu = 0; mu < 4; ++mu) {
                    for (int nu = 0; nu < 4; ++nu)
                        jet.g(mu, nu) = g_ad(mu, nu).value();
                }

                // Reshape the flat Jacobian into dg(a, mu, nu) = d g_{mu nu} / d x^a
                for (int mu = 0; mu < 4; ++mu) {
                    for (int nu = 0; nu < 4; ++nu)
                        for (int a = 0; a < 4; ++a)
                            jet.dg(a, mu, nu) = jac[(mu * 4 + nu) * 4 + a];
                }*/
            }
            if (metric_.has_closed_form_inverse()) {
                metric_.inverse_components(x, jet.g_inv);
            }
            else {
                jet.g_inv = invert_metric(jet.g);
            }

            jet.dg_inv = propagate_inverse_derivative(jet.g_inv, jet.dg);

            return jet;
        }

        // Cheaper variant when only dg is needed
        void eval_dg_isolated(const Tensor1R& x, Tensor2R& g, Tensor3<Real>& dg) const {
            // skips invert_metric()/propagate_inverse_derivative()
            // for callers (e.g. a Christoffel-only code path) that don't need dg_inv
            if (metric_.has_analytical_gradient()) {
                metric_.components(x, g);
                metric_.gradient_components(x, dg);
            }
            else {
                // Ensure THIS instance's stack is the one Adept records onto. See
                // the threading contract note above.
                /*stack_.activate();
                Tensor1AD x_ad;
                for (int a = 0; a < 4; ++a) x_ad(a) = x(a);

                // Clear the previous assignment step from the stack
                stack_.new_recording();
                Tensor2AD g_ad;
                metric_.components(x_ad, g_ad);

                // Register independent/dependent variables for the Jacobian
                // Requires Tensor storage to be contiguous row-major, so
                // &x_ad(0) / &g_ad(0,0) are valid starts of 4- and 16-element runs.
                stack_.independent(&x_ad(0), 4);
                stack_.dependent(&g_ad(0, 0), 16);

                // Compute the Jacobian dg/dx
                // Jacobian is (16 outputs) x (4 inputs). Forward mode costs one
                // sweep per INPUT direction; reverse mode costs one sweep per
                // OUTPUT. Since n_inputs(4) < n_outputs(16), forward is cheaper --
                // jacobian_forward() fills row-major:
                //   jac[output_index * n_inputs + input_index]
                Real jac[16 * 4];
                stack_.jacobian_forward(jac);

                for (int mu = 0; mu < 4; ++mu) {
                    for (int nu = 0; nu < 4; ++nu)
                        jet.g(mu, nu) = g_ad(mu, nu).value();
                }

                // Reshape the flat Jacobian into dg(a, mu, nu) = d g_{mu nu} / d x^a
                for (int mu = 0; mu < 4; ++mu) {
                    for (int nu = 0; nu < 4; ++nu)
                        for (int a = 0; a < 4; ++a)
                            jet.dg(a, mu, nu) = jac[(mu * 4 + nu) * 4 + a];
                }*/
            }
        }

    private:
        const IMetric& metric_;
    };

    inline MetricJet differentiate(const Tensor1R& x, const IMetric& metric) {
        MetricJet jet;
        jet.x = x;

        if (metric.has_analytical_gradient()) {
            metric.components(x, jet.g);
            metric.gradient_components(x, jet.dg);
        }
        if (metric.has_closed_form_inverse()) {
            metric.inverse_components(x, jet.g_inv);
        }
        else {
            jet.g_inv = invert_metric(jet.g);
        }

        jet.dg_inv = propagate_inverse_derivative(jet.g_inv, jet.dg);

        return jet;
    }

    /*inline MetricDifferentiator& get_threadsafe_mdf(const IMetric& metric) {
        // One MetricDifferentiator per (thread, metric) pair, created lazily
        // the first time each thread touches each metric. thread_local gives
        // every worker thread its own map without any manual thread-id
        // bookkeeping; each entry owns its own adept::Stack, so threads never
        // contend for Adept's thread-local "current stack" pointer.
        thread_local std::unordered_map<const IMetric*, std::unique_ptr<MetricDifferentiator>> cache;

        auto it = cache.find(&metric);
        if (it == cache.end()) {
            it = cache.emplace(&metric, std::make_unique<MetricDifferentiator>(metric)).first;
        }
        return *it->second;
    }

    inline MetricJet evaluate_threadsafe(const IMetric& metric, const Tensor1R& x) {
        return get_threadsafe_mdf(metric).evaluate(x);
    }

    inline void evaluate_dg_isolate_threadsafe(const IMetric& metric, const Tensor1R& x, Tensor2R& g, Tensor3<Real>& dg) {
        get_threadsafe_mdf(metric).eval_dg_isolated(x, g, dg);
    }*/

    inline Tensor2R invert_metric(const Tensor2R& g) {
        // Gauss-Jordan elimination
        Real a[4][8];
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) a[i][j] = g(i, j);
            for (int j = 0; j < 4; ++j) a[i][4 + j] = (i == j) ? static_cast<Real>(1) : static_cast<Real>(0);
        }

        for (int col = 0; col < 4; ++col) {
            int pivot = col;
            Real best = std::abs(a[col][col]);
            for (int r = col + 1; r < 4; ++r) {
                if (std::abs(a[r][col]) > best) { best = std::abs(a[r][col]); pivot = r; }
            }
            if (pivot != col) std::swap(a[pivot], a[col]);

            const Real diag = a[col][col]; // Singularities must be avoided when using this path
            for (int j = 0; j < 8; ++j) a[col][j] /= diag;

            for (int r = 0; r < 4; ++r) {
                if (r == col) continue;
                const Real factor = a[r][col];
                for (int j = 0; j < 8; ++j) a[r][j] -= factor * a[col][j];
            }
        }

        Tensor2R g_inv;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                g_inv(i, j) = a[i][4 + j];
        return g_inv;
    }

    // Differentiate g^{-1} g = I w.r.t. coordinate x^a:
    //   d_a(g^{-1}) g + g^{-1} d_a(g) = 0
    //   d_a(g^{-1}) = -g^{-1} [d_a g] g^{-1}
    //
    // For each coordinate direction, sandwich dg[a] between two copies of g_inv
    inline Tensor3<Real> propagate_inverse_derivative(const Tensor2R& g_inv, const Tensor3<Real>& dg) {
        Tensor3<Real> dg_inv;
        for (int a = 0; a < 4; ++a) {
            Tensor2R dg_a;
            for (int mu = 0; mu < 4; ++mu)
                for (int nu = 0; nu < 4; ++nu)
                    dg_a(mu, nu) = dg(a, mu, nu);

            Tensor2R sandwich = -Fastor::matmul(g_inv, Fastor::matmul(dg_a, g_inv));

            for (int mu = 0; mu < 4; ++mu)
                for (int nu = 0; nu < 4; ++nu)
                    dg_inv(a, mu, nu) = sandwich(mu, nu);
        }
        return dg_inv;
    }
}

#endif //GEODESIC_DIFFERENTIATION_HPP