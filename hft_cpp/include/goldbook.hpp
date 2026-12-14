#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <optional>
#include <unordered_map>
#include <vector>

namespace goldbook {

using OrderId = std::uint64_t;
using PriceTicks = std::int64_t;
using Lots = std::uint64_t;

enum class Side : std::uint8_t { Buy, Sell };

struct Fill {
    OrderId resting_id;
    PriceTicks price_ticks;
    Lots lots;
};

struct Execution {
    std::vector<Fill> fills;
    Lots unfilled;
};

struct Level {
    PriceTicks price_ticks;
    Lots total_lots;
    std::size_t order_count;
};

class OrderBook {
public:
    // Rest only non-crossing limit orders. Aggression is execute_ioc().
    void add(OrderId id, Side side, PriceTicks price_ticks, Lots lots);
    // Cancel is by resting order ID and has no execution side effects.
    void cancel(OrderId id);
    // Reducing quantity at same price preserves FIFO. Increasing or repricing loses it.
    void amend(OrderId id, PriceTicks new_price_ticks, Lots new_lots);
    // Match best price, then oldest resting orders. Unfilled size is discarded.
    Execution execute_ioc(Side aggressor, Lots lots,
                          std::optional<PriceTicks> limit_ticks = std::nullopt);
    [[nodiscard]] std::optional<PriceTicks> best_bid() const noexcept;
    [[nodiscard]] std::optional<PriceTicks> best_ask() const noexcept;
    [[nodiscard]] std::size_t order_count() const noexcept { return locations_.size(); }
    [[nodiscard]] std::vector<Level> depth(Side side, std::size_t n = 5) const;
    [[nodiscard]] bool check_invariants() const;
    [[nodiscard]] bool contains(OrderId id) const { return locations_.count(id) != 0; }

private:
    struct Order {
        OrderId id;
        Lots lots;
    };
    struct PriceLevel {
        Lots total = 0;
        std::list<Order> queue;
    };
    using BidLevels = std::map<PriceTicks, PriceLevel, std::greater<PriceTicks>>;
    using AskLevels = std::map<PriceTicks, PriceLevel, std::less<PriceTicks>>;
    struct Location {
        Side side;
        PriceTicks price;
        std::list<Order>::iterator order;
    };

    BidLevels bids_;
    AskLevels asks_;
    std::unordered_map<OrderId, Location> locations_;

    [[nodiscard]] bool crosses(Side side, PriceTicks price) const noexcept;
};

} // namespace goldbook
