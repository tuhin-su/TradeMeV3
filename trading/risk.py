class Risk:

    def __init__(self):
        self.balance = 100000
        self.daily_loss = 0

    def can_trade(self):
        if self.daily_loss < -0.03 * self.balance:
            return False
        return True

    def position_size(self, confidence):
        return min(0.02, 0.01 * confidence**2)