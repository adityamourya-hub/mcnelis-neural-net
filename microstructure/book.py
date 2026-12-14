"""Educational deterministic limit-order matching engine.

Prices are positive integer ticks, quantities are positive integer lots.
This models one hypothetical venue; it is NOT reconstructed XAU/USD spot depth.
Operations prioritize best price, then FIFO arrival. No orders leave this process.
"""
from collections import deque
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Fill:
    resting_id: str
    price_ticks: int
    quantity: int


@dataclass
class _Order:
    order_id: str
    side: str
    price_ticks: int
    quantity: int


class LimitOrderBook:
    """Deterministic single-threaded price-time engine.

    Price discovery sorts active levels, hence O(M log M) best-level lookup.
    This reference implementation prioritizes correctness over HFT latency.
    """
    def __init__(self):
        self.orders = {}
        self.levels = {"B": {}, "S": {}}

    @staticmethod
    def _check_side(side):
        if side not in ("B", "S"):
            raise ValueError("side must be B or S")

    @staticmethod
    def _check_positive(value, name):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    def best(self, side):
        self._check_side(side)
        prices = self.levels[side]
        return (max(prices) if side == "B" else min(prices)) if prices else None

    def depth(self, levels=5):
        self._check_positive(levels, "levels")
        result = {}
        for side in ("B", "S"):
            active = sorted(self.levels[side], reverse=side == "B")[:levels]
            result[side] = [
                {"price_ticks": p, "quantity": sum(self.orders[k].quantity for k in self.levels[side][p])}
                for p in active
            ]
        return result

    def _remove(self, order_id):
        o = self.orders.pop(order_id)
        q = self.levels[o.side][o.price_ticks]
        q.remove(order_id)
        if not q:
            del self.levels[o.side][o.price_ticks]
        return o

    def add(self, order_id, side, price_ticks, quantity):
        self._check_side(side)
        self._check_positive(price_ticks, "price_ticks")
        self._check_positive(quantity, "quantity")
        if not isinstance(order_id, str) or not order_id:
            raise ValueError("order_id must be a nonempty string")
        if order_id in self.orders:
            raise ValueError("duplicate order id")
        opposite = self.best("S" if side == "B" else "B")
        if opposite is not None and ((side == "B" and price_ticks >= opposite) or
                                     (side == "S" and price_ticks <= opposite)):
            raise ValueError("crossing resting order: use execute()")
        o = _Order(order_id, side, price_ticks, quantity)
        self.orders[order_id] = o
        self.levels[side].setdefault(price_ticks, deque()).append(order_id)

    def cancel(self, order_id):
        if order_id not in self.orders:
            raise KeyError(order_id)
        self._remove(order_id)

    def replace(self, order_id, quantity, price_ticks=None):
        """Quantity reduction keeps priority; increase or price change resets FIFO."""
        self._check_positive(quantity, "quantity")
        old = self.orders.get(order_id)
        if old is None:
            raise KeyError(order_id)
        price = old.price_ticks if price_ticks is None else price_ticks
        self._check_positive(price, "price_ticks")
        if price == old.price_ticks and quantity <= old.quantity:
            old.quantity = quantity
            return
        side = old.side
        self._remove(order_id)
        try:
            self.add(order_id, side, price, quantity)
        except Exception:
            self.add(order_id, side, old.price_ticks, old.quantity)
            raise

    def execute(self, side, quantity, limit_ticks: Optional[int] = None):
        """IOC incoming side, matching best-priced oldest resting orders.

        Return (fills, unfilled_lots). Unfilled lots never rest in the book.
        """
        self._check_side(side)
        self._check_positive(quantity, "quantity")
        if limit_ticks is not None:
            self._check_positive(limit_ticks, "limit_ticks")
        resting_side = "S" if side == "B" else "B"
        remaining = quantity
        fills = []
        while remaining:
            best = self.best(resting_side)
            if best is None:
                break
            if limit_ticks is not None and (
                (side == "B" and best > limit_ticks) or
                (side == "S" and best < limit_ticks)
            ):
                break
            key = self.levels[resting_side][best][0]
            o = self.orders[key]
            taken = min(remaining, o.quantity)
            fills.append(Fill(key, best, taken))
            remaining -= taken
            o.quantity -= taken
            if not o.quantity:
                self._remove(key)
        return fills, remaining

    def check(self):
        """Assert every active order occurs exactly once at its own price level."""
        seen = set()
        for side in ("B", "S"):
            for price, queue in self.levels[side].items():
                assert queue
                for key in queue:
                    assert key not in seen
                    seen.add(key)
                    order = self.orders[key]
                    assert order.side == side
                    assert order.price_ticks == price
                    assert order.quantity > 0
        assert seen == set(self.orders)
        bid, ask = self.best("B"), self.best("S")
        assert bid is None or ask is None or bid < ask
        return True
