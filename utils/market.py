import time
import pandas as pd
try:
    import exchange_calendars as xcals
except ImportError:
    xcals = None
from datetime import datetime, time as dtime, timedelta
import pytz
from utils.logger import Logger

_log = Logger("Market")

class MarketCalendar:
    """
    NSE India specific market calendar with robust fallback.
    """
    def __init__(self):
        self.nse = None
        # Try multiple codes for India. Many library versions use XBOM/XBSE for BSE 
        # which share identical holidays/hours with NSE.
        for code in ["XNSE", "NSE", "XBOM", "XBSE", "BSE"]:
            try:
                self.nse = xcals.get_calendar(code)
                _log.info(f"Loaded exchange calendar: {code}")
                break
            except Exception:
                continue
        
        if not self.nse:
            _log.warning("Could not load exchange_calendars. Using internal fallback logic.")

    def is_open_now(self) -> bool:
        """Check if the market is open, using library or fallback logic."""
        now_utc = pd.Timestamp.now(tz="UTC")
        if self.nse:
            try:
                # Compatibility: Try is_open_now, then is_open_on_minute
                if hasattr(self.nse, 'is_open_now'):
                    return self.nse.is_open_now()
                else:
                    return self.nse.is_open_on_minute(now_utc)
            except Exception as exc:
                _log.debug(f"Calendar check failed, using fallback: {exc}")
        
        return self._get_fallback_status() == "OPEN"

    def _get_fallback_status(self) -> str:
        """
        Internal fallback logic for when exchange_calendars is unavailable.
        Uses standard NSE hours: 9:15 AM - 3:30 PM IST (Asia/Kolkata).
        """
        try:
            tz = pytz.timezone("Asia/Kolkata")
            now = datetime.now(tz)
            
            # Check weekends (Saturday=5, Sunday=6)
            if now.weekday() >= 5:
                return "CLOSED (Weekend)"
            
            # Check standard fixed holidays (Hardcoded safeguards)
            # April 14: Ambedkar Jayanti
            if now.month == 4 and now.day == 14:
                return "CLOSED (Holiday: Ambedkar Jayanti)"
            
            curr_time = now.time()
            start = dtime(9, 15)
            end = dtime(15, 30)
            
            if start <= curr_time <= end:
                return "OPEN"
            else:
                return "CLOSED (Outside Hours)"
        except Exception as e:
            _log.error(f"Fallback check error: {e}")
            return "ERROR"

    def is_trading_day(self, date_str: str = None) -> bool:
        """Check if a specific date (YYYY-MM-DD) is a trading session."""
        if self.nse:
            try:
                dt = date_str or datetime.now(pytz.timezone("Asia/Kolkata")).strftime('%Y-%m-%d')
                return self.nse.is_session(dt)
            except Exception:
                pass
        
        # Fallback trading day check
        status = self._get_fallback_status()
        return "Weekend" not in status and "Holiday" not in status

    def wait_for_open(self, sleep_interval: int = 60):
        """
        Blocking call. If market is closed, sleep until it opens.
        """
        while not self.is_open_now():
            status = self._get_fallback_status()
            
            if self.nse:
                try:
                    now = pd.Timestamp.now(tz="UTC")
                    today_ist = datetime.now(pytz.timezone("Asia/Kolkata")).strftime('%Y-%m-%d')
                    
                    if not self.is_trading_day(today_ist):
                        next_session = self.nse.next_session(today_ist)
                        next_open = self.nse.session_open(next_session)
                        _log.warning(f"MARKET CLOSED: Today ({today_ist}) is a Holiday or Weekend.")
                        _log.info(f"Next session starts: {next_session} at {next_open} (UTC)")
                        time.sleep(3600)
                        continue

                    # Try to find today's open time
                    try:
                        open_time = self.nse.session_open(today_ist)
                        if now < open_time:
                            diff = (open_time - now).total_seconds()
                            _log.info(f"Market opens in {int(diff/60)} minutes. Waiting...")
                            time.sleep(min(diff + 1, sleep_interval))
                            continue
                    except:
                        pass
                except Exception as exc:
                    _log.debug(f"Calendar wait logic failed: {exc}")

            # Fallback wait logic
            _log.warning(f"MARKET CLOSED ({status}). Standing by...")
            time.sleep(sleep_interval)

        _log.success("MARKET OPEN: Resuming execution.")

market_cal = MarketCalendar()
