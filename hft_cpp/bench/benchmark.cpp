#include "goldbook.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace goldbook;
using Clock = std::chrono::steady_clock;
struct Samples {
    std::vector<double> nanoseconds;
    double total_ns = 0;
};

double percentile(std::vector<double> values, double proportion) {
    if (values.empty()) return 0;
    const auto index = std::max<std::size_t>(0, static_cast<std::size_t>(std::ceil(proportion * values.size()))-1);
    std::nth_element(values.begin(), values.begin()+index, values.end());
    return values[index];
}

void print_stat(const char* name, const Samples& sample) {
    if (sample.nanoseconds.empty()) return;
    std::cout << "  \"" << name << "\": {\"count\": " << sample.nanoseconds.size()
              << ", \"p50_ns\": " << percentile(sample.nanoseconds, 0.50)
              << ", \"p95_ns\": " << percentile(sample.nanoseconds, 0.95)
              << ", \"p99_ns\": " << percentile(sample.nanoseconds, 0.99)
              << ", \"mean_ns\": " << sample.total_ns / sample.nanoseconds.size()
              << "}";
}

int main(int argc, char** argv) {
 try {
    std::size_t iterations = 20000;
    if (argc > 1) {
        const auto text = std::string(argv[1]);
        if (text.empty() || text[0] == '-') throw std::invalid_argument("invalid iteration count");
        iterations = std::stoull(text);
    }
    if (iterations < 100 || iterations > 1000000) throw std::invalid_argument("iterations 100..1000000 required");
    const std::size_t warmup = std::max<std::size_t>(100, iterations / 8);
    OrderBook b;
    std::vector<OrderId> bid_ids;
    bid_ids.reserve(warmup + iterations / 4);
    for (std::size_t i=1; i<=warmup; ++i) {
        b.add(i, Side::Buy, 100000-static_cast<PriceTicks>(i%16), 4);
        bid_ids.push_back(i);
        b.add(i+10000000, Side::Sell, 100200+static_cast<PriceTicks>(i%16), 12);
    }
    // Timer samples each operation; tail latency includes chrono overhead & OS scheduling.
    // The workload is deterministic and intentionally not tied to a real exchange feed.
    std::map<std::string, Samples> samples;
    OrderId next_id = 20000000;
    std::size_t cancel_idx = 0;
    const auto overall_start = Clock::now();
    for (std::size_t i=0;i<iterations;++i) {
        const auto which = i%4;
        const auto started = Clock::now();
        const char* label = nullptr;
        if (which == 0) {
            label = "add";
            const auto id=next_id++;
            b.add(id, Side::Buy, 99980-static_cast<PriceTicks>(i%16), 2);
            bid_ids.push_back(id);
        } else if (which == 1) {
            label = "amend";
            const auto id = bid_ids.back();
            b.amend(id, 99980-static_cast<PriceTicks>((i-1)%16), 1);
        } else if (which == 2) {
            label = "cancel";
            const auto id = bid_ids[cancel_idx++];
            b.cancel(id);
        } else {
            label = "execute_ioc";
            b.execute_ioc(Side::Buy, 1, 100230);
        }
        const auto duration = std::chrono::duration<double,std::nano>(Clock::now()-started).count();
        auto& bucket = samples[label];
        bucket.nanoseconds.push_back(duration);
        bucket.total_ns += duration;
    }
    const auto overall_end = Clock::now();
    const double elapsed = std::chrono::duration<double>(overall_end-overall_start).count();
    if (!b.check_invariants()) throw std::runtime_error("invariant failure during benchmark");
    std::cout << std::fixed << std::setprecision(5);
    std::cout << "{\n  \"language\": \"C++17\",\n  \"workload\": \"synthetic_fixed_seedless_mix\","
              << "\n  \"iterations\": " << iterations
              << ",\n  \"warmup_orders_each_side\": " << warmup
              << ",\n  \"wall_seconds\": " << elapsed
              << ",\n  \"throughput_events_per_sec\": " << iterations/elapsed
              << ",\n  \"timer\": \"steady_clock_each_operation\","
              << "\n  \"tail_includes_timer_overhead\": true,\n";
    std::size_t index=0;
    for (const auto& [name,sample]:samples) {
        print_stat(name.c_str(),sample);
        if (++index<samples.size()) std::cout << ",";
        std::cout << "\n";
    }
    std::cout << ",  \"final_resting_orders\": " << b.order_count()
              << ",\n  \"invariants_ok\": true,"
              << "\n  \"disclaimer\": \"Not live exchange latency or market execution performance\"\n}\n";
    return 0;
 } catch (const std::exception& e) {
    std::cerr << "benchmark error: " << e.what() << '\n';
    return 1;
 }
}
