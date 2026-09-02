#pragma once
#ifndef AXML_RINDLER_HPP
#define AXML_RINDLER_HPP

#include <cmath>
#include "../core/metric.hpp"

namespace grs {

    class RindlerMetric final : public IMetric {
    public:
        explicit RindlerMetric(const Real proper_acceleration) : a_(proper_acceleration) {}
        void components(const Tensor1R &x, Tensor2R &g) const override { components_impl(x, g); }
        void components(const Tensor1AD &x, Tensor2AD &g) const override { components_impl(x, g); }

        std::string name() const override { return "Rindler (Radar)"; }

        std::size_t parameter_count() const override { return 1; }

        std::string parameter_name(size_t index) const override {
            if (index == 0) return "proper_acceleration";
            throw std::logic_error("Only one parameter");
        }

        bool has_closed_form_inverse() const override {return true;}

        void inverse_components(const Tensor1R &x, Tensor2R &g) const override {
            g.eye();
            const Real base = std::exp(2.0 * a_ * x(1));
            g(0, 0) = -1.0 / base;
            g(1, 1) = 1.0 / base;
        }

        bool has_analytical_gradient() const override {return true;}

        void gradient_components(const Tensor1R &x, Tensor3<Real> &dg) const override {
            dg.zeros();
            const Real base = std::exp(2.0 * a_ * x(1));
            dg(1, 0, 0) = -2.0 * a_ * base;
            dg(1, 1, 1) = 2.0 * a_ * base;
        }
    private:
        Real a_;
        template <typename T>
        void components_impl(const Tensor1<T> &x, Tensor2<T> &g) const {
            g.zeros();
            g(0, 0) = -exp(2.0 * a_ * x(1));
            g(1, 1) = exp(2.0 * a_ * x(1));
            g(2, 2) = 1;
            g(3, 3) = 1;
        }
    };

}

#endif //AXML_RINDLER_HPP