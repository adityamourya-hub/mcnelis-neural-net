#include "goldbook.hpp"
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
using namespace goldbook;

void require(bool yes, const std::string& what) {
    if (!yes) throw std::runtime_error("test failed: " + what);
}

template<class F> void should_throw(F&& fn) {
    bool threw = false;
    try { fn(); } catch (const std::exception&) { threw = true; }
    require(threw, "expected exception");
}

int main() {
 try {
    {
        OrderBook b;
        b.add(1, Side::Sell, 101, 4);
        b.add(2, Side::Sell, 101, 3);
        b.add(3, Side::Sell, 105, 9);
        b.add(4, Side::Buy, 99, 11);
        const auto e = b.execute_ioc(Side::Buy, 8, 102);
        require(e.unfilled == 1 && e.fills.size() == 2, "partial IOC");
        require(e.fills[0].resting_id == 1 && e.fills[1].resting_id == 2, "FIFO");
        require(*b.best_ask() == 105 && *b.best_bid() == 99, "best spread");
        require(b.depth(Side::Sell)[0].total_lots == 9, "depth volume");
        require(b.check_invariants(), "invariants after execution");
        should_throw([&] { b.add(5, Side::Buy, 106, 1); });
        require(b.order_count() == 2, "rejected crossing order leaves book unchanged");
    }
    {
        OrderBook b;
        b.add(1, Side::Buy, 98, 4);
        b.add(2, Side::Buy, 98, 6);
        b.amend(1, 98, 2);
        auto e = b.execute_ioc(Side::Sell, 2);
        require(e.fills[0].resting_id == 1, "reduction keeps queue priority");
        b.add(3, Side::Buy, 98, 2);
        b.amend(2, 98, 10);
        e = b.execute_ioc(Side::Sell, 2);
        require(e.fills[0].resting_id == 3, "size increase loses priority");
        require(b.check_invariants(), "post-amend invariants");
    }
    {
        OrderBook b;
        b.add(22, Side::Buy, 95, 7);
        b.add(23, Side::Sell, 105, 1);
        should_throw([&] { b.amend(22, 106, 1); });
        require(b.contains(22) && b.best_bid() == 95, "crossing amend rejected atomically");
        should_throw([&] { b.add(22, Side::Buy, 90, 5); });
        should_throw([&] { b.cancel(999); });
        should_throw([&] { b.add(10, Side::Sell, 0, 1); });
        b.cancel(22);
        require(!b.best_bid(), "empty book");
        require(b.check_invariants(), "post-cancel invariants");
    }
    {
        OrderBook b;
        b.add(1, Side::Sell, 100, std::numeric_limits<Lots>::max());
        should_throw([&] { b.add(2, Side::Sell, 100, 1); });
        require(b.order_count() == 1 && b.check_invariants(), "overflow rejection");
    }
    std::cout << "PASS goldbook C++ deterministic tests\n";
    return 0;
 } catch (const std::exception& exc) {
    std::cerr << exc.what() << "\n";
    return 1;
 }
}
