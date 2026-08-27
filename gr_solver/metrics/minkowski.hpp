#pragma once
#ifndef GEODESIC_MINKOWSKI_HPP
#define GEODESIC_MINKOWSKI_HPP

#include "../core/metric.hpp"

namespace grs {
    class MinkowskiMetric final : public IMetric {
    public:
        MinkowskiMetric() = default;

        void components(const Tensor1R& x, Tensor2R& g) const override {
            components_impl(x, g);
        }
        void components(const Tensor1AD& x, Tensor2AD& g) const override {
            components_impl(x, g);
        }

        std::string name() const override { return "Minkowski (Cartesian)"; }
        std::size_t parameter_count() const override { return 0; }
        std::string parameter_name(std::size_t) const override { return ""; }

        bool has_closed_form_inverse() const override { return true; }
        void inverse_components(const Tensor1R& x, Tensor2R& g_inv) const override {
            components_impl(x, g_inv); // Inverse same as g
        }

        bool has_analytical_gradient() const override { return true; }
        void gradient_components(const Tensor1R &x, Tensor3<Real> &dg) const override {
            dg.zeros();
        }

        bool has_known_killing_vectors() const override { return true; }
        std::size_t killing_vector_count() const override { return 10; } // Poincare group
        Tensor1R killing_vector(const std::size_t index, const Tensor1R& x) const override {
            const Real tt = x(0), xx = x(1), yy = x(2), zz = x(3);
            switch (index) {
                case 0: return {1, 0, 0, 0};
                case 1: return {0, 1, 0, 0};
                case 2: return {0, 0, 1, 0};
                case 3: return {0, 0, 0, 1};
                case 4: return {0.0, -yy, xx, 0.0};
                case 5: return {0.0, 0.0, -zz, yy};
                case 6: return {0.0, -zz, 0.0, xx};
                case 7: return {xx, tt, 0.0, 0.0};
                case 8: return {yy, 0.0, tt, 0.0};
                case 9: return {zz, 0.0, 0.0, tt};
                default: return {0.0, 0.0, 0.0, 0.0};
            }
        }

    private:
        template <typename T>
        static void components_impl(const Tensor1<T>& x, Tensor2<T>& g) {
            g.zeros();
            g(0, 0) = -1.0;
            g(1, 1) = 1.0;
            g(2, 2) = 1.0;
            g(3, 3) = 1.0;
        }
    };
}

#endif //GEODESIC_MINKOWSKI_HPP