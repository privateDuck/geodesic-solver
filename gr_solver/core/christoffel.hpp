#pragma once
#ifndef GEODESIC_CHRISTOFFEL_HPP
#define GEODESIC_CHRISTOFFEL_HPP

#include "types.hpp"
#include "differentiation.hpp"

namespace grs {

    // Gamma^k_{i j} = 1/2 g^{k l} ( d_i g_{j l} + d_j g_{i l} - d_l g_{i j} )
    // christ[a](mu,nu)
    inline Tensor3<Real> chris_from_jet(const MetricJet& jet) {
        enum {i, j, k, l, m};
        Tensor3<Real> chris;
        chris.zeros();
        const auto term1 = Fastor::einsum<Fastor::Index<k, l>, Fastor::Index<i, j, l>>(jet.g_inv, jet.dg);
        const auto term2 = Fastor::einsum<Fastor::Index<k, l>, Fastor::Index<j, i, l>>(jet.g_inv, jet.dg);
        const auto term3 = Fastor::einsum<Fastor::Index<k, l>, Fastor::Index<l, i, j>>(jet.g_inv, jet.dg);

        return Fastor::evaluate(0.5 * (term1 + term2 - term3));
    }
    inline Tensor3<Real> chris_at(const IMetric& metric, const Tensor1R& x) {
        const MetricDifferentiator diff(metric);
        const auto jet = diff.evaluate(x);
        return chris_from_jet(jet);
    }

}

#endif //GEODESIC_CHRISTOFFEL_HPP