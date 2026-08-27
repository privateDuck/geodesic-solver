#pragma once
#ifndef GEODESIC_TYPES_HPP
#define GEODESIC_TYPES_HPP

#include "../include/adept/adept.h"
#include "../include/Fastor/Fastor.h"
// --- Scalar types --------------------------------------------------------
//
// Real:   plain double. Used everywhere derivatives are not being taken
//         directly -- i.e. the hot integration loop, once a MetricJet
//         (value + derivatives) has already been produced.
//
// ADReal: adept::adouble. Used only inside metric evaluation when we
//         need d(g)/d(x). Adept records operations on a thread-local
//         adept::Stack; ownership/lifetime of that Stack is managed by
//         MetricDifferentiator (see core/differentiation.hpp), not by
//         individual metrics.

namespace grs {
    using Real   = double;
    using ADReal = adept::adouble;

    template <typename T> using Tensor1 = Fastor::Tensor<T, 4>;
    template <typename T> using Tensor2 = Fastor::Tensor<T, 4, 4>;
    template <typename T> using Tensor3 = Fastor::Tensor<T, 4, 4, 4>;

    using Tensor1R = Tensor1<Real>;
    using Tensor2R = Tensor2<Real>;
    using Tensor1AD = Tensor1<ADReal>;
    using Tensor2AD = Tensor2<ADReal>;

    enum CoordIdx : int { IDX_T = 0, IDX_X = 1, IDX_Y = 2, IDX_Z = 3};
    enum class ParticleClass { Massive, Massless };
}

#endif //GEODESIC_TYPES_HPP