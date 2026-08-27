#pragma once
#ifndef AXML_REGISTRY_HPP
#define AXML_REGISTRY_HPP

#include "../core/types.hpp"
#include "../core/metric.hpp"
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
            MetricDescriptor descriptor;
            descriptor.id = id;
            descriptor.display_name = std::move(display_name);
            descriptor.parameter_names = std::move(parameter_names);
            Entry entry;
            entry.descriptor = std::move(descriptor);
            entry.factory = std::move(factory);
            entries_.emplace(id, std::move(entry));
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
            const auto it = entries_.find(id);
            if (it == entries_.end()) {
                throw std::logic_error("undefined metric id");
            }
            return it->second.descriptor;
        }
        bool contains(const std::string& id) const {
            const auto it = entries_.find(id);
            return it != entries_.end();
        }

        // Throws std::invalid_argument if id is unknown or params.size()
        // doesn't match the registered parameter count
        std::unique_ptr<IMetric> create(const std::string& id, const std::vector<Real>& params) const {
            if (const auto& desc = descriptor(id); desc.parameter_names.size() != params.size()) {
                throw std::logic_error("Incorrect number of parameters supplied");
            }
            return entries_.at(id).factory(params);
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
    void register_builtin_metrics();


}

#endif //AXML_REGISTRY_HPP