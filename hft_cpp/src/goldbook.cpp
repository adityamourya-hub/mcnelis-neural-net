#include "goldbook.hpp"

#include <algorithm>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace goldbook {
namespace {
void validate_positive(OrderId id, PriceTicks price, Lots lots) {
    if (id == 0 || price <= 0 || lots == 0) {
        throw std::invalid_argument("id, price and lots must be positive");
    }
}
void validate_trade(Lots lots, const std::optional<PriceTicks>& limit) {
    if (lots == 0 || (limit && *limit <= 0)) {
        throw std::invalid_argument("invalid IOC quantity/price");
    }
}
void add_volume_checked(Lots current, Lots delta) {
    if (current > std::numeric_limits<Lots>::max() - delta) {
        throw std::overflow_error("price level volume overflow");
    }
}
} // namespace

bool OrderBook::crosses(Side side, PriceTicks price) const noexcept {
    if (side == Side::Buy) {
        return !asks_.empty() && price >= asks_.begin()->first;
    }
    return !bids_.empty() && price <= bids_.begin()->first;
}

std::optional<PriceTicks> OrderBook::best_bid() const noexcept {
    return bids_.empty() ? std::nullopt : std::optional<PriceTicks>(bids_.begin()->first);
}
std::optional<PriceTicks> OrderBook::best_ask() const noexcept {
    return asks_.empty() ? std::nullopt : std::optional<PriceTicks>(asks_.begin()->first);
}

void OrderBook::add(OrderId id, Side side, PriceTicks price, Lots lots) {
    validate_positive(id, price, lots);
    if (locations_.count(id)) throw std::invalid_argument("duplicate resting order id");
    if (crosses(side, price)) throw std::invalid_argument("crossed resting order: use execute_ioc");

    if (side == Side::Buy) {
        auto& level = bids_[price];
        add_volume_checked(level.total, lots);
        level.queue.push_back({id, lots});
        try {
            locations_.emplace(id, Location{side, price, std::prev(level.queue.end())});
        } catch (...) {
            level.queue.pop_back();
            if (level.queue.empty()) bids_.erase(price);
            throw;
        }
        level.total += lots;
    } else {
        auto& level = asks_[price];
        add_volume_checked(level.total, lots);
        level.queue.push_back({id, lots});
        try {
            locations_.emplace(id, Location{side, price, std::prev(level.queue.end())});
        } catch (...) {
            level.queue.pop_back();
            if (level.queue.empty()) asks_.erase(price);
            throw;
        }
        level.total += lots;
    }
}

void OrderBook::cancel(OrderId id) {
    const auto it = locations_.find(id);
    if (it == locations_.end()) throw std::out_of_range("unknown resting order id");
    const auto place = it->second;
    if (place.side == Side::Buy) {
        auto level = bids_.find(place.price);
        level->second.total -= place.order->lots;
        level->second.queue.erase(place.order);
        if (level->second.queue.empty()) bids_.erase(level);
    } else {
        auto level = asks_.find(place.price);
        level->second.total -= place.order->lots;
        level->second.queue.erase(place.order);
        if (level->second.queue.empty()) asks_.erase(level);
    }
    locations_.erase(it);
}

void OrderBook::amend(OrderId id, PriceTicks new_price, Lots new_lots) {
    if (new_price <= 0 || new_lots == 0) throw std::invalid_argument("invalid amend");
    const auto it = locations_.find(id);
    if (it == locations_.end()) throw std::out_of_range("unknown resting order id");
    const auto location = it->second;
    const auto old_lots = location.order->lots;
    if (location.price == new_price && new_lots <= old_lots) {
        if (location.side == Side::Buy) {
            bids_.find(location.price)->second.total -= (old_lots - new_lots);
        } else {
            asks_.find(location.price)->second.total -= (old_lots - new_lots);
        }
        location.order->lots = new_lots;
        return;
    }
    if (crosses(location.side, new_price)) throw std::invalid_argument("crossing amendment");

    // For ordinary valid sizes, cancel/re-add changes the FIFO position.
    // Precheck level totals so overflow cannot mutate old order state.
    Lots existing = 0;
    if (location.side == Side::Buy) {
        const auto target = bids_.find(new_price);
        if (target != bids_.end()) existing = target->second.total;
    } else {
        const auto target = asks_.find(new_price);
        if (target != asks_.end()) existing = target->second.total;
    }
    if (location.price == new_price) existing -= old_lots;
    add_volume_checked(existing, new_lots);
    cancel(id);
    add(id, location.side, new_price, new_lots);
}

Execution OrderBook::execute_ioc(Side aggressor, Lots lots,
                                 std::optional<PriceTicks> limit) {
    validate_trade(lots, limit);
    Execution result{{}, lots};
    if (aggressor == Side::Buy) {
        while (result.unfilled && !asks_.empty()) {
            auto level = asks_.begin();
            if (limit && level->first > *limit) break;
            auto order = level->second.queue.begin();
            const Lots taken = std::min(result.unfilled, order->lots);
            result.fills.push_back({order->id, level->first, taken});
            result.unfilled -= taken;
            level->second.total -= taken;
            order->lots -= taken;
            if (order->lots == 0) {
                locations_.erase(order->id);
                level->second.queue.erase(order);
            }
            if (level->second.queue.empty()) asks_.erase(level);
        }
    } else {
        while (result.unfilled && !bids_.empty()) {
            auto level = bids_.begin();
            if (limit && level->first < *limit) break;
            auto order = level->second.queue.begin();
            const Lots taken = std::min(result.unfilled, order->lots);
            result.fills.push_back({order->id, level->first, taken});
            result.unfilled -= taken;
            level->second.total -= taken;
            order->lots -= taken;
            if (order->lots == 0) {
                locations_.erase(order->id);
                level->second.queue.erase(order);
            }
            if (level->second.queue.empty()) bids_.erase(level);
        }
    }
    return result;
}

std::vector<Level> OrderBook::depth(Side side, std::size_t n) const {
    std::vector<Level> result;
    result.reserve(n);
    if (side == Side::Buy) {
        for (const auto& [price, level] : bids_) {
            if (result.size() == n) break;
            result.push_back(Level{price, level.total, level.queue.size()});
        }
    } else {
        for (const auto& [price, level] : asks_) {
            if (result.size() == n) break;
            result.push_back(Level{price, level.total, level.queue.size()});
        }
    }
    return result;
}

bool OrderBook::check_invariants() const {
    if (!bids_.empty() && !asks_.empty() && bids_.begin()->first >= asks_.begin()->first) return false;
    std::size_t counted = 0;
    const auto check_levels = [&](const auto& levels, Side side) {
        for (const auto& [price, level] : levels) {
            if (price <= 0 || level.queue.empty()) return false;
            Lots total = 0;
            for (auto iter = level.queue.begin(); iter != level.queue.end(); ++iter) {
                if (iter->id == 0 || iter->lots == 0) return false;
                if (total > std::numeric_limits<Lots>::max() - iter->lots) return false;
                total += iter->lots;
                const auto loc = locations_.find(iter->id);
                if (loc == locations_.end() || loc->second.side != side ||
                    loc->second.price != price || loc->second.order != iter) return false;
                ++counted;
            }
            if (level.total != total) return false;
        }
        return true;
    };
    return check_levels(bids_, Side::Buy) && check_levels(asks_, Side::Sell) && counted == locations_.size();
}

} // namespace goldbook
