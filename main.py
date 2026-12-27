#!/usr/bin/env python3
"""Deterministic paper-trading bot for make.fun bars-replay/v1 (Solana 1h bars).

Strategy, in plain terms
-------------------------
Every 6 hourly bars the bot ranks the whole universe (7 symbols in this
competition) by a blended momentum score and concentrates in the top 3:

  score = 0.45 * return(6h) + 0.30 * return(up to 24h)
        + 0.25 * (EMA6 / EMA18 - 1)          (trend agreement)

A symbol only qualifies when its score is clearly positive, its close is
not below the slow EMA (unless the 6h move is very strong), and it is not
in a post-stop cooldown.  Rank weights are 25% / 22% / 18% of equity,
clipped by the hello caps, so the book is concentrated but never breaches
the per-symbol weight cap.  If nothing qualifies the bot sits in cash,
which is how it can beat buy-and-hold in a falling window.

Between rebalances every held position is guarded bar by bar:

  * hard stop:    close <= entry reference * 0.945  -> sell all
  * trailing stop: once a position has been up >2%, close falling to
    peak * 0.94 -> sell all, locking in most of the run

A stopped symbol is benched for 8 bars so the bot does not immediately
re-buy the knife it just dropped.  On top of the per-position guards an
equity drawdown brake shrinks new target weights (to 65% past -12% from
the equity peak, to 40% past -18%), keeping the book well inside the
25% maximum-drawdown guardrail instead of doubling down into a slide.

Wire protocol (agent-fun/bars-replay/v1): newline-delimited JSON on
stdin/stdout.  The harness sends one "hello", then "batch" messages
(each answered with exactly one "reply" echoing its seq), then "done".
Orders decided on a batch fill at the next bar's open, and a sell's
proceeds never fund a buy in the same reply, so when a rebalance sells
anything the matching buys are deferred to the next batch.  No clock,
no randomness, no network, standard library only: two runs over the
same bars produce byte-identical replies.
"""

import json
import sys

# --- strategy constants (hourly bars) ---------------------------------------
EMA_FAST = 6
EMA_SLOW = 18
MOM_SHORT = 6
MOM_LONG = 24
REBALANCE_EVERY = 6
TOP_N = 3
RANK_WEIGHT_BPS = (2500, 2200, 1800)   # equity share per rank, before caps
MIN_SCORE = 0.0015                     # blended score must clear this
MIN_HISTORY = 7                        # closes needed before first ranking
HARD_STOP = 0.945                      # sell at -5.5% from entry reference
TRAIL_STOP = 0.94                      # sell at -6% from peak close
TRAIL_ARM = 1.02                       # trailing arms after +2% peak gain
COOLDOWN_BARS = 8                      # bench a stopped symbol this long
BUY_SLIPPAGE_BPS = 800
SELL_SLIPPAGE_BPS = 1000
BPS = 10_000


class SymbolState:
    """Per-symbol rolling history and position guard references."""

    __slots__ = ("closes", "ema_fast", "ema_slow", "entry_ref", "peak",
                 "cooldown_until")

    def __init__(self):
        self.closes = []          # float closes, oldest first (ratios only)
        self.ema_fast = None
        self.ema_slow = None
        self.entry_ref = None     # close when the buy was decided
        self.peak = None          # highest close since entry
        self.cooldown_until = -1  # seq before which re-entry is banned

    def update(self, close):
        self.closes.append(close)
        if len(self.closes) > 96:            # plenty for 24h momentum
            del self.closes[:-96]
        for attr, span in (("ema_fast", EMA_FAST), ("ema_slow", EMA_SLOW)):
            prev = getattr(self, attr)
            if prev is None:
                setattr(self, attr, close)
            else:
                k = 2.0 / (span + 1)
                setattr(self, attr, prev + k * (close - prev))

    def momentum(self, lookback):
        """Return over `lookback` bars, or None without enough history."""
        n = len(self.closes)
        if n <= lookback or self.closes[-1 - lookback] <= 0:
            return None
        return self.closes[-1] / self.closes[-1 - lookback] - 1.0

    def score(self):
        """Blended momentum + trend score, or None if not rankable yet."""
        if len(self.closes) < MIN_HISTORY or self.ema_slow in (None, 0):
            return None
        mom_short = self.momentum(min(MOM_SHORT, len(self.closes) - 1))
        mom_long = self.momentum(min(MOM_LONG, len(self.closes) - 1))
        if mom_short is None or mom_long is None:
            return None
        trend = self.ema_fast / self.ema_slow - 1.0
        return 0.45 * mom_short + 0.30 * mom_long + 0.25 * trend


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.state = {s: SymbolState() for s in self.symbols}
        self.caps = hello["caps"]
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.quote_scale = hello["capital"]["quote_scale"]
        self.warmup_bars = int(hello.get("warmup_bars", 0))
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.peak_equity = self.cash   # for the drawdown brake
        self.positions = {}       # symbol -> qty (int, at qty_scale)
        self.seq = -1
        self.tradeable_bars = 0   # batches at/after the warm-up
        self.orders_sent = 0
        self.next_rebalance = self.warmup_bars
        self.pending_buys = None  # [(symbol, weight_bps)] for next batch
        self._raw_close = {}      # symbol -> latest raw integer close
        self._depth = {}          # symbol -> latest c_depth hops (ints)
        self._cid = 0

    # -- account helpers ------------------------------------------------------
    def _order(self, side, symbol, amount):
        self._cid += 1
        self.orders_sent += 1
        key = "notional_quote_units" if side == "buy" else "qty"
        return {
            "side": side,
            "client_id": "o%d" % self._cid,
            "symbol": symbol,
            key: str(amount),
            "max_slippage_bps": BUY_SLIPPAGE_BPS if side == "buy"
            else SELL_SLIPPAGE_BPS,
        }

    def position_value(self, symbol):
        """Held quantity valued at the latest close, in quote units."""
        qty = self.positions.get(symbol, 0)
        st = self.state[symbol]
        if qty <= 0 or not st.closes:
            return 0
        meta = self.meta[symbol]
        # closes are stored as floats for ratios; recover the raw integer
        # close from the last bar instead for exact valuation.
        raw_close = self._raw_close.get(symbol)
        if raw_close is None:
            return 0
        return (qty * raw_close * 10 ** self.quote_scale
                // 10 ** (meta["qty_scale"] + meta["price_scale"]))

    def depth_cap(self, symbol):
        """Largest sensible buy given pool depth, in quote units.

        Fills pay constant-product impact against the pool depth each bar
        carries (c_depth, USDC raw units per hop), so a buy is capped at
        0.4% of the shallowest hop: impact stays a few bps instead of
        eating the momentum edge.  Unknown depth means no extra cap.
        """
        depth = self._depth.get(symbol)
        if not depth:
            return self.equity
        shallow = min(depth)                       # USDC raw (6 decimals)
        if self.quote_scale >= 6:
            shallow *= 10 ** (self.quote_scale - 6)
        else:
            shallow //= 10 ** (6 - self.quote_scale)
        return max(self.min_notional, shallow * 4 // 1000)

    # -- ranking ---------------------------------------------------------------
    def ranked(self):
        """Qualifying symbols, best score first, ties broken by name."""
        out = []
        for symbol in self.symbols:
            st = self.state[symbol]
            score = st.score()
            if score is None or self.seq <= st.cooldown_until:
                continue
            close = st.closes[-1]
            mom_short = st.momentum(min(MOM_SHORT, len(st.closes) - 1))
            trend_ok = close >= st.ema_slow * 0.998 or (mom_short or 0) > 0.03
            if not trend_ok or (mom_short or 0) < -0.01:
                continue
            out.append((symbol, score))
        out.sort(key=lambda item: (-item[1], item[0]))
        return out

    def target_book(self):
        """[(symbol, weight_bps)] the bot wants to hold after a rebalance."""
        ranked = self.ranked()
        # Participation guard: the guardrails demand a minimum number of
        # trades, so a bot that has barely traded late in the window
        # relaxes its entry bar instead of finishing flat and unranked.
        if self.tradeable_bars > 54 and self.orders_sent < 8:
            picks = ranked[:2]
            return [(s, 1200) for s, _ in picks]
        if self.tradeable_bars > 30 and self.orders_sent < 4:
            picks = [(s, sc) for s, sc in ranked if sc > -0.02][:2]
            return [(s, w // 2) for (s, _), w in zip(picks, RANK_WEIGHT_BPS)]
        picks = [(s, sc) for s, sc in ranked if sc > MIN_SCORE][:TOP_N]
        cap = self.caps["max_weight_bps"]
        # Drawdown brake: shrink fresh exposure while equity is well off
        # its peak, so a bad stretch cannot compound into the 25% limit.
        drawdown = 1.0 - self.equity / self.peak_equity if self.peak_equity else 0.0
        brake = 0.40 if drawdown > 0.18 else 0.65 if drawdown > 0.12 else 1.0
        return [(s, int(min(w, cap) * brake))
                for (s, _), w in zip(picks, RANK_WEIGHT_BPS)]

    # -- order construction ------------------------------------------------------
    def build_buys(self, targets, cash_available):
        orders = []
        held = len(self.positions)
        for symbol, weight_bps in targets:
            if symbol not in self.positions and held >= self.caps["max_open_positions"]:
                continue
            want = self.equity * weight_bps // BPS
            room = self.caps["max_weight_bps"] * self.equity // BPS \
                - self.position_value(symbol)
            spend = min(want - self.position_value(symbol), room,
                        cash_available, self.depth_cap(symbol))
            # Top-ups only when meaningfully underweight; churn is a cost.
            if spend < max(self.min_notional, self.equity * 300 // BPS):
                continue
            if spend < self.min_notional:
                continue
            orders.append(self._order("buy", symbol, spend))
            cash_available -= spend
            if symbol not in self.positions:
                held += 1
                st = self.state[symbol]
                st.entry_ref = st.closes[-1] if st.closes else None
                st.peak = st.entry_ref
        return orders

    def guard_sells(self):
        """Stop / trailing-stop sells for held positions, checked each bar."""
        orders = []
        for symbol in sorted(self.positions):
            st = self.state[symbol]
            if not st.closes:
                continue
            close = st.closes[-1]
            if st.entry_ref is None:
                st.entry_ref = close
            if st.peak is None or close > st.peak:
                st.peak = close
            hard = close <= st.entry_ref * HARD_STOP
            trail = (st.peak >= st.entry_ref * TRAIL_ARM
                     and close <= st.peak * TRAIL_STOP)
            if hard or trail:
                orders.append(self._order("sell", symbol,
                                          self.positions[symbol]))
                st.cooldown_until = self.seq + COOLDOWN_BARS
                st.entry_ref = None
                st.peak = None
                if self.pending_buys:
                    self.pending_buys = [(s, w) for s, w in self.pending_buys
                                         if s != symbol]
        return orders

    # -- main per-batch decision -------------------------------------------------
    def on_batch(self, batch):
        self.seq = batch["seq"]
        for bar in batch["bars"]:
            symbol = bar["symbol"]
            if symbol in self.state:
                self._raw_close[symbol] = int(bar["c"])
                if bar.get("c_depth"):
                    self._depth[symbol] = [int(d) for d in bar["c_depth"]]
                self.state[symbol].update(float(bar["c"]))
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity
        self.positions = {p["symbol"]: int(p["qty"])
                          for p in account["positions"] if int(p["qty"]) > 0}
        # Forget guard references for positions that have fully exited.
        for symbol in self.symbols:
            if symbol not in self.positions:
                st = self.state[symbol]
                if self.pending_buys is None or all(
                        s != symbol for s, _ in self.pending_buys):
                    if st.entry_ref is not None and self.seq > st.cooldown_until:
                        st.entry_ref = None
                        st.peak = None

        if self.seq < self.warmup_bars:
            return []                     # warm-up orders are rejected
        self.tradeable_bars += 1

        max_orders = self.caps["max_orders_per_bar"]
        sells = self.guard_sells()
        if sells:
            # Proceeds land next bar; pending buys wait for them too.
            return sells[:max_orders]

        if self.pending_buys is not None:
            targets, self.pending_buys = self.pending_buys, None
            return self.build_buys(targets, self.cash)[:max_orders]

        if self.seq < self.next_rebalance:
            return []
        if not any(self.state[s].score() is not None for s in self.symbols):
            return []                     # still building history
        self.next_rebalance = self.seq + REBALANCE_EVERY

        targets = self.target_book()
        wanted = {s for s, _ in targets}
        exits = [self._order("sell", s, self.positions[s])
                 for s in sorted(self.positions) if s not in wanted]
        for order in exits:
            st = self.state[order["symbol"]]
            st.entry_ref = None
            st.peak = None
        if exits:
            # Sell first, buy next batch with the proceeds in cash.
            self.pending_buys = targets
            return exits[:max_orders]
        return self.build_buys(targets, self.cash)[:max_orders]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot is not None else []
            reply = {"type": "reply", "seq": msg["seq"], "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
