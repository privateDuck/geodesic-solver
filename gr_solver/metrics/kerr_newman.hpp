#pragma once
#ifndef AXML_KERR_NEWMAN_HPP
#define AXML_KERR_NEWMAN_HPP

#include <cmath>
#include "../core/metric.hpp"

namespace grs {

inline Tensor2R flat_g()
{
	// Minkowski metric in (-,+,+,+) signature
	Tensor2R g;
	g.eye();
	g(0,0) = -1.0;
	return g;
}

inline Real spatial_norm(const Tensor1R& t) {
	return std::sqrt(t(1) * t(1) + t(2) * t(2) + t(3) * t(3));
}

inline Real spatial_norm2(const Tensor1R& t) {
	return t(1) * t(1) + t(2) * t(2) + t(3) * t(3);
}

inline Tensor1R kerr_schild_r_deriv(const Tensor1R& x, const Real a, Real& r_out, Real& r2_out)
{
	constexpr Real SQRT2 = 1.4142135623730950488016887242097;
	// X <= (0, x, y, z)
	const Real b = spatial_norm2(x) - a * a;
	// Compute r^2 and r

	const Real delta = sqrt(b * b + 4.0 * a * a * x(3) * x(3));
	const Real r2 = 0.5L * (b + delta);
	const Real r = sqrt(std::fmaxl(r2, 1e-12));
	r_out = r;
	r2_out = r2;

	const Real chi = std::sqrt(b + delta);
	// Derivatives of r w.r.t. coordinates
	const Real dr_dx = 0.5L * SQRT2 * x(1) * chi / delta;
	const Real dr_dy = 0.5L * SQRT2 * x(2) * chi / delta;
	const Real dr_dz = 0.5L * SQRT2 * x(3) * (spatial_norm2(x) + a * a + delta) / (delta * chi);

	return Tensor1R({0.0, dr_dx, dr_dy, dr_dz});
}

inline void kerr_schild_k_f_deriv(const Tensor1R& x, const Real a, const Real M, const Real Q, Tensor1R& dfdp_out, Tensor2R& dkdp_out, Real& f_out, Tensor1R& k_out) {
	Real r, r2;
	Tensor1R drdp = kerr_schild_r_deriv(x, a, r, r2);

	const Real df = r2 * r2 + a * a * x(3) * x(3);
	const Real df2 = df * df;
	const Real dk = r2 + a * a;
	const Real dk2 = dk * dk;

	const Real k1 = (r * x(1) + a * x(2));
	const Real k2 = (r * x(2) - a * x(1));

	f_out = r2 * (2.0 * M * r - Q * Q) / df;

	// Derivatives of f w.r.t. coordinates
	dfdp_out[0] = 0.0;
	dfdp_out[1] = 2 * (-2 * (2 * M * r - Q * Q) * r2 * r2 + (3 * M * r - Q * Q) * df) * r * drdp[1] / df2;
	dfdp_out[2] = 2 * (-2 * (2 * M * r - Q * Q) * r2 * r2 + (3 * M * r - Q * Q) * df) * r * drdp[2] / df2;
	dfdp_out[3] = (2 * (-(2 * M * r - Q * Q) * (a * a * x(3) + 2 * r2 * r * drdp[3]) * r + (3 * M * r - Q * Q) * df * drdp[3]) * r) / df2;

	const Real dk1dx = (dk * (x(1) * drdp[1] + r) - 2 * k1 * r * drdp[1]) / dk2;
	const Real dk1dy = (dk * (a + x(1) * drdp[2]) - 2 * k1 * r * drdp[2]) / dk2;
	const Real dk1dz = (x(1) * dk - 2 * k1 * r) * drdp[3] / dk2;

	const Real dk2dx = (dk * (x(2) * drdp[1] - a) - 2 * k2 * r * drdp[1]) / dk2;
	const Real dk2dy = (dk * (x(2) * drdp[2] + r) - 2 * k2 * r * drdp[2]) / dk2;
	const Real dk2dz = ((x(2)*dk - 2*k2*r) * drdp[3]) / dk2;

	const Real dk3dx = -x(3) * drdp[1] / r2;
	const Real dk3dy = -x(3) * drdp[2] / r2;
	const Real dk3dz = (r - x(3) * drdp[3]) / r2;

	k_out(0) = 1.0;
	k_out(1) = k1 / dk;
	k_out(2) = k2 / dk;
	k_out(3) = x(3) / r;

	// Derivatives of k w.r.t. coordinates
	dkdp_out(0, Fastor::all) = 0.0;
	dkdp_out(1, Fastor::all) = Tensor1R({0.0, dk1dx, dk2dx, dk3dx});
	dkdp_out(2, Fastor::all) = Tensor1R({0.0, dk1dy, dk2dy, dk3dy});
	dkdp_out(3, Fastor::all) = Tensor1R({0.0, dk1dz, dk2dz, dk3dz});
}

inline Tensor2R kerr_schild_g(const Tensor1R& x, const Real M, const Real a, const Real Q)
{
	// g_uv = n_uv + f*k_u*k_v
	const Tensor2R n_uv = flat_g();
	// p <= (0, x, y, z)
	const auto rho = spatial_norm2(x) - a * a;

	// Compute r^2 and r
	const Real r2 = 0.5 * (rho + sqrt(rho * rho + 4.0 * a * a * x(3) * x(3)));
	const Real r = sqrt(std::fmax(r2, 1e-12));

	const Real denom_k = std::fmax(r2 + a * a, 1e-12);
	const Real denom_f = std::fmax(r2 * r2 + a * a * x(3) * x(3), 1e-12);

	const Tensor1R k =
		{1.0,
		(r * x(1) + a * x(2)) / denom_k,
		(r * x(2) - a * x(1)) / denom_k,
		x(3) / r};

	const auto f = r2 * (2.0 * M * r - Q * Q) / denom_f;
	const auto g = Fastor::evaluate(n_uv + f * Fastor::outer(k, k));

    return g;
}

inline Tensor2R kerr_schild_g_inv(const Tensor1R& x, const Real M, const Real a, const Real Q)
{
	// g_uv = n_uv + f*k_u*k_v
	const Tensor2R n_uv = flat_g();
	// p <= (0, x, y, z)
	const Real rho = spatial_norm2(x) - a * a;

	// Compute r^2 and r
	const Real r2 = 0.5 * (rho + sqrt(rho * rho + 4.0 * a * a * x(3) * x(3)));
	const Real r = sqrt(std::fmax(r2, 1e-12));

	const Real denom_k = std::fmax(r2 + a * a, 1e-12);
	const Real denom_f = std::fmax(r2 * r2 + a * a * x(3) * x(3), 1e-12);

	const Tensor1R k =
	{
		-1.0,
		(r * x(1) + a * x(2)) / denom_k,
		(r * x(2) - a * x(1)) / denom_k,
		x(3) / r
	};

	const Real f = r2 * (2.0 * M * r - Q * Q) / denom_f;

	const Tensor2R g = n_uv - f * Fastor::outer(k, k);

	return g;
}

inline Tensor3<Real> kerr_schild_dg(const Tensor1R& x, const Real M, const Real a, const Real Q)
{
	// g_uv = n_uv + f*k_u*k_v
	// d_w(g_uv) = d_wf*k_u*k_v + f*d_wk_u*k_v + f*k_u*d_wk_v

	Tensor1R dfdx;
	Tensor2R dkdx;
	Real f;
	Tensor1R k;
	Tensor3<Real> dg;

	kerr_schild_k_f_deriv(x, a, M, Q, dfdx, dkdx, f, k);

	for (size_t i = 0; i < 4; i++)
	{
		Tensor1R dkdx_i = dkdx(i, Fastor::all);

		dg(i, Fastor::all, Fastor::all) = Fastor::evaluate(
			dfdx(i) * Fastor::outer(k, k) +
			f * Fastor::outer(dkdx_i, k) +
			f * Fastor::outer(k, dkdx_i)
		);
	}

	return dg;
}

inline Tensor3<Real> kerr_schild_dg_inv(const Tensor1R& x, const Real M, const Real a, const Real Q)
{
	// g^uv = n^uv - f*k^u*k^v
	// d_w(g^uv) = -d_wf*k^u*k^v - f*d_wk^u*k^v - f*k^u*d_wk^v
	Tensor1R dfdx;
	Tensor2R dkdx;
	Real f;
	Tensor1R k;
	Tensor3<Real> dg_inv;

	kerr_schild_k_f_deriv(x, a, M, Q, dfdx, dkdx, f, k);

	k(0) = -k(0); // raise the index of k (k is in flat background. Therefore, k^u = n_uv * k_v)

	// t components of dkdx is always zero (k0 == 0.0)
	// and dkdt is also always zero
	// Thus we dont need to raise its index separately.
	// dkdx_u == dkdx^u

	for (size_t i = 0; i < 4; i++)
	{
		Tensor1R dkdx_i = dkdx(i, Fastor::all);

		dg_inv(i, Fastor::all, Fastor::all) = Fastor::evaluate(
			dfdx(i) * Fastor::outer(k, k) -
			f * Fastor::outer(dkdx_i, k) -
			f * Fastor::outer(k, dkdx_i)
		);
	}

	return dg_inv;
}

    class KerrNewmanMetric final : public IMetric {
    public:
	    KerrNewmanMetric(Real mass, Real spin, Real charge)
		    : m_(mass),
		      a_(spin),
		      q_(charge) {
	    }

        void components(const Tensor1R &x, Tensor2R &g) const override {
		    components_impl(x, g);
	    }

        void components(const Tensor1AD &x, Tensor2AD &g) const override {
		    //components_impl(x, g);
	    }

        [[nodiscard]] std::string name() const override { return "Kerr-Newman (Kerr Schild)"; }

        [[nodiscard]] std::size_t parameter_count() const override { return 3; }

        [[nodiscard]] std::string parameter_name(size_t index) const override {
            switch (index) {
                case 0:
                return "mass";
                case 1:
                return "spin";
                case 2:
                return "charge";
                default:
            	return "none";
                //throw std::invalid_argument("Invalid index");
            }
        }

        [[nodiscard]] bool has_known_killing_vectors() const override {return true;}

        [[nodiscard]] std::size_t killing_vector_count() const override { return 1;}

		[[nodiscard]] Tensor1R killing_vector(std::size_t index, const Tensor1R &x) const override {
			if (true) { //if (index == 0) {
				return {0.0, -x(2), x(1), 0.0}; // rotation around z-axis
			}
			throw std::invalid_argument("Invalid index");
		}

        [[nodiscard]] bool has_closed_form_inverse() const override {return true;}

        void inverse_components(const Tensor1R &x, Tensor2R &g) const override {
	        g = kerr_schild_g_inv(x, m_, a_, q_);
        }

        [[nodiscard]] bool has_analytical_gradient() const override {return true;}

        void gradient_components(const Tensor1R &x, Tensor3<Real> &dg) const override {
	        dg = kerr_schild_dg(x, m_, a_, q_);
        }

	private:
		Real m_, a_, q_;
		template <typename T>
		void components_impl(const Tensor1<T> &x, Tensor2<T> &g) const {
			g = kerr_schild_g(x, m_, a_, q_);
		}
    };

}

#endif //AXML_KERR_NEWMAN_HPP