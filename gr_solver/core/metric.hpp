#pragma once
#ifndef GEODESIC_METRIC_HPP
#define GEODESIC_METRIC_HPP

#include "types.hpp"

namespace grs {
    class IMetric {
    public:
        virtual ~IMetric() = default;

        // g_{mu nu}(x) non differentiated evaluation.
        virtual void components(const Tensor1R& x, Tensor2R& g) const = 0;
        // g_{mu nu}(x) evaluated with AD-active coordinates, for use by
        // MetricDifferentiator to extract d(g)/d(x).
        virtual void components(const Tensor1AD& x, Tensor2AD& g) const = 0;

        virtual std::string name() const = 0;

        // Number of free parameters this metric takes and their names
        virtual std::size_t parameter_count() const = 0;
        virtual std::string parameter_name(size_t index) const = 0;

        // Default behavior (AD gradients, numeric inverse, no known Killing vectors)
        virtual bool has_closed_form_inverse() const { return false; }
        virtual void inverse_components(const Tensor1R& /*x*/, Tensor2R& /*ginv*/) const {}

        virtual bool has_analytical_gradient() const { return false; }
        virtual void gradient_components(const Tensor1R& x, Tensor3<Real>& dg) const {}

        virtual bool has_known_killing_vectors() const { return false; }
        virtual std::size_t killing_vector_count() const { return 0; }
        virtual Tensor1R killing_vector(std::size_t /*index*/, const Tensor1R& /*x*/) const { return Tensor1R(); }
    };
}

#endif //GEODESIC_METRIC_HPP