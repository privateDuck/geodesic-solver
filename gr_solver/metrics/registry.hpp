#pragma once
#ifndef AXML_REGISTRY_HPP
#define AXML_REGISTRY_HPP

#include "../core/types.hpp"
#include "../core/metric.hpp"
#include "../metrics/minkowski.hpp"
#include <memory>
#include <string>
#include <vector>
#include <functional>
#include <mutex>
#include <ranges>

namespace grs {

    struct MetricDescriptor {
        std::string id;
        std::string display_name;
        std::vector<std::string> parameter_names;
    };

    class MetricRegistry {
    public:
        static MetricRegistry& instance() {
            static MetricRegistry instance;
            return instance;
        }

        using Factory = std::function<std::unique_ptr<IMetric>(const std::vector<Real>&)>;
        MetricRegistry(const MetricRegistry&) = delete;
        MetricRegistry& operator=(const MetricRegistry&) = delete;

        void register_metric(const std::string& id, std::string display_name,
                      std::vector<std::string> parameter_names, Factory factory) {
            std::lock_guard lock(mutex_);
            entries_[id] = Entry{
                MetricDescriptor{std::move(id), std::move(display_name), std::move(parameter_names)},
                std::move(factory)
            };
        }

        // Sorted by display_name for stable UI ordering.
        std::vector<MetricDescriptor> available_metrics() const {
            std::vector<MetricDescriptor> result;
            result.reserve(entries_.size());
            for (const auto &[descriptor, factory]: entries_ | std::views::values) {
                result.push_back(descriptor);
            }
            std::ranges::sort(result, [](const MetricDescriptor &a, const MetricDescriptor &b) {
                return a.display_name < b.display_name;
            });
            return result;
        }
        const MetricDescriptor& descriptor(const std::string& id) const {
            std::lock_guard lock(mutex_);
            auto it = entries_.find(id);
            if (it == entries_.end()) {
                throw std::invalid_argument("MetricRegistry: unknown metric id '" + id + "'");
            }
            return it->second.descriptor;
        }
        bool contains(const std::string& id) const {
            std::lock_guard lock(mutex_);
            return entries_.contains(id);
        }

        // Throws std::invalid_argument if id is unknown or params.size()
        // doesn't match the registered parameter count
        std::unique_ptr<IMetric> create(const std::string& id, const std::vector<Real>& params) const {
            Factory factory_copy;
            {
                std::size_t expected_param_count = 0;
                std::lock_guard lock(mutex_);
                const auto it = entries_.find(id);
                if (it == entries_.end()) {
                    throw std::invalid_argument("MetricRegistry: unknown metric id '" + id + "'");
                }
                expected_param_count = it->second.descriptor.parameter_names.size();
                if (params.size() != expected_param_count) {
                    throw std::invalid_argument(
                        "MetricRegistry: metric '" + id + "' expects " +
                        std::to_string(expected_param_count) + " parameters, got " +
                        std::to_string(params.size()));
                }
                // Metric construction is caller code we don't control and shouldn't
                // hold the registry's mutex while it runs.
                factory_copy = it->second.factory;
            }
            return factory_copy(params);
        }

    private:
        MetricRegistry() = default;
        struct Entry {
            MetricDescriptor descriptor;
            Factory factory;
        };

        mutable std::mutex mutex_{};
        std::unordered_map<std::string, Entry> entries_{};
    };

    // Registers every built-in metric (Minkowski, Rindler, FLRW, Godel,
    // Kerr-Newman) with MetricRegistry::instance(). Call this once at
    // startup, e.g. first thing in main(). See metric_registry.cpp for why
    // this is an explicit function rather than automatic static-init
    // registration.
    inline void register_builtin_metrics() {
            auto& reg = MetricRegistry::instance();

    reg.register_metric("minkowski", "Minkowski (Cartesian)", {},
        [](const std::vector<Real>&) -> std::unique_ptr<IMetric> {
            return std::make_unique<MinkowskiMetric>();
        });

    reg.register_metric("rindler", "Rindler (Cartesian)", {"proper_acceleration"},
        [](const std::vector<Real>& p) -> std::unique_ptr<IMetric> {
            return std::make_unique<RindlerMetric>(p[0]);
        });

    reg.register_metric("godel", "Godel", {"omega"},
        [](const std::vector<Real>& p) -> std::unique_ptr<IMetric> {
            return std::make_unique<GodelMetric>(p[0]);
        });

    reg.register_metric("kerr_newman", "Kerr-Newman (Cartesian Kerr-Schild)",
        {"mass", "spin", "charge"},
        [](const std::vector<Real>& p) -> std::unique_ptr<IMetric> {
            return std::make_unique<KerrNewmanMetric>(p[0], p[1], p[2]);
        });

    // FLRWMetric::Params needs a ScaleFactorFn (a function object), not
    // a plain number -- but MetricRegistry::Factory's signature is
    // uniform (vector<Real> in, IMetric out) so the UI can treat every
    // metric identically. The translation from numeric UI parameters
    // to the richer function-valued type happens HERE, inside this one
    // factory lambda, not in the registry itself.
    //
    //   params = [curvature_k, expansion_law_code, rate_or_scale_param]
    //   expansion_law_code: 0 = matter (a ~ t^(2/3)),
    //                        1 = radiation (a ~ t^(1/2)),
    //                        2 = de Sitter (a ~ exp(H t))
    reg.register_metric("flrw", "FLRW (comoving Cartesian)",
        {"curvature_k", "expansion_law_code", "rate_or_scale_param"},
        [](const std::vector<Real>& p) -> std::unique_ptr<IMetric> {
            const Real k = p[0];
            const int law = static_cast<int>(p[1]);
            const Real rate = p[2];

            FLRWMetric::ScaleFactorFn a, a_dot;
            switch (law) {
                case 0: // matter-dominated: a(t) = (t / rate)^(2/3)
                    a     = [rate](const Real t) { return std::pow(t / rate, static_cast<Real>(2) / 3); };
                    a_dot = [rate](const Real t) { return (static_cast<Real>(2) / 3) * std::pow(t / rate, static_cast<Real>(-1) / 3) / rate; };
                    break;
                case 1: // radiation-dominated: a(t) = (t / rate)^(1/2)
                    a     = [rate](const Real t) { return std::sqrt(t / rate); };
                    a_dot = [rate](const Real t) { return 0.5 / (rate * std::sqrt(t / rate)); };
                    break;
                case 2: // de Sitter: a(t) = exp(rate * t)
                default:
                    a     = [rate](Real t) { return std::exp(rate * t); };
                    a_dot = [rate](Real t) { return rate * std::exp(rate * t); };
                    break;
            }
            return std::make_unique<FLRWMetric>(k, a, a_dot);
        });
    }
}

#endif //AXML_REGISTRY_HPP