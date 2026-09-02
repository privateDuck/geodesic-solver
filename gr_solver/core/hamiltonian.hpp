#pragma once
#ifndef GEODESIC_HAMILTONIAN_HPP
#define GEODESIC_HAMILTONIAN_HPP

#include "types.hpp"
#include "differentiation.hpp"

namespace grs {

    // Phase-space state (x^u, p_u). x is contra, p is covariant
    // the natural momentum variable for the Hamiltonian formulation.
    struct PhaseState {
        Tensor1R x;
        Tensor1R p;
    };

    // (dx/dlambda, dp/dlambda) from Hamilton's equations:
    //   dx^mu/dlambda =  dH/dp_mu =  g^{mu nu} p_nu
    //   dp_mu/dlambda = -dH/dx^mu = -1/2 (d_mu g^{ab}) p_a p_b
    struct PhaseDerivative {
        Tensor1R dx;
        Tensor1R dp;
    };

    // Particle mass is omitted from the rhs
    inline PhaseDerivative hamiltonian_rhs(const MetricJet& jet, const Tensor1R& p) {
        PhaseDerivative result;
        // g^{mu nu} p_nu
        enum {mu, nu, vu};
        result.dx = Fastor::einsum<Fastor::Index<mu, nu>, Fastor::Index<nu>>(jet.g_inv, p);
        // -1/2 (d_mu g^{nu vu}) p_nu p_vu
        result.dp = -0.5 * Fastor::einsum<Fastor::Index<mu, nu, vu>, Fastor::Index<nu>, Fastor::Index<vu>>(jet.dg_inv, p, p);
        return result;
    }

    // H(x,p) itself. Used both as the mass-shell constraint value
    // (massive: -1/2, massless: 0) and as a per-step integration-quality
    // diagnostic (drift from the expected constant should stay near zero).
    inline Real hamiltonian_value(const MetricJet& jet, const Tensor1R& p) {
        // 1/2 (g^{mu nu}) p_mu p_nu
        enum {mu, nu};
        using namespace Fastor;
        const auto H = evaluate(einsum<Index<mu, nu>, Index<mu>, Index<nu>>(jet.g_inv, p, p)).toscalar() * 0.5;
        return H;
    }

    // Reprojects p onto the correct mass shell for the given ParticleClass
    // without altering its direction, correcting accumulated numerical
    // drift. Called periodically by integrators
    // (see IntegratorConfig::renormalize_every), not every substep.
    inline Tensor1R renormalize_momentum(const MetricJet& jet, const Tensor1R& p, const ParticleClass cls, const Real mass) {
        enum {i, j};
        using namespace Fastor;
        const auto K = cls == ParticleClass::Massive ? -mass * mass : 0.0;
        const auto g0i = jet.g(0, seq(1, 3));
        const auto gij = jet.g(seq(1, 3), seq(1, 3));
        const auto A = jet.g(0, 0);
        const auto B = evaluate(einsum<Index<i>, Index<i>>(g0i, p)).toscalar();
        const auto C = evaluate(einsum<Index<i, j>, Index<i>, Index<j>>(gij, p, p)).toscalar() - K;

        auto delta = B * B - 4.0 * A * C;
        if (delta < 0.0) throw std::runtime_error("Negative discriminant when solving for mass shell constraint");
        delta = std::sqrt(delta);
        const auto cd1 = (-B + delta) / (2.0 * A);
        const auto cd2 = -(B + delta) / (2.0 * A);
        if (std::abs(cd1 - p(0)) < std::abs(cd2 - p(0))) {
            auto p_new = p;
            p_new(0) = cd1;
            return p_new;
        }
        auto p_new = p;
        p_new(0) = cd2;
        return p_new;
    }

}


#endif //GEODESIC_HAMILTONIAN_HPP