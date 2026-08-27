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

    PhaseDerivative hamiltonian_rhs(const MetricJet& jet, const Tensor1R& p);

    // H(x,p) itself. Used both as the mass-shell constraint value
    // (massive: -1/2, massless: 0) and as a per-step integration-quality
    // diagnostic (drift from the expected constant should stay near zero).
    Real hamiltonian_value(const MetricJet& jet, const Tensor1R& p);

    // Reprojects p onto the correct mass shell for the given ParticleClass
    // without altering its direction, correcting accumulated numerical
    // drift. Called periodically by integrators
    // (see IntegratorConfig::renormalize_every), not every substep.
    Tensor1R renormalize_momentum(const MetricJet& jet, const Tensor1R& p, ParticleClass cls);

}


#endif //GEODESIC_HAMILTONIAN_HPP