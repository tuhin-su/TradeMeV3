class Execution:

    def __init__(self):
        self.trade = None

    def on_tick(self, signal, price):
        if self.trade:
            entry, side = self.trade

            pnl = (price - entry) * side

            if abs(pnl) > entry * 0.01:
                self.trade = None
                return pnl

        elif signal:
            self.trade = (price, signal)

        return 0