# ratelimit.py: a small in-memory rate limiter for the public demo.
#
# Two limits:
#   per visitor (IP address): at most N questions in any rolling hour
#   global: at most M LLM answers per day, so a free API quota can't be used up
#
# In-memory is enough for one server; it resets on restart. (Several servers
# would need a shared store such as Redis.)

import threading
import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, per_ip_per_hour, per_day, clock=time.time):
        self.per_ip, self.per_day, self.clock = per_ip_per_hour, per_day, clock
        self.hits = defaultdict(deque)          # ip -> timestamps of recent questions
        self.day, self.day_count = None, 0
        self.lock = threading.Lock()

    def allow(self, ip):
        """Returns (allowed, reason). Counts the request only if it's allowed."""
        now = self.clock()
        with self.lock:
            today = time.strftime("%Y-%m-%d", time.gmtime(now))
            if today != self.day:
                self.day, self.day_count = today, 0
            recent = self.hits[ip]
            while recent and now - recent[0] > 3600:
                recent.popleft()
            if len(recent) >= self.per_ip:
                return False, f"Limit reached: {self.per_ip} questions per hour per visitor. Try again later."
            if self.day_count >= self.per_day:
                return False, "The demo's daily question limit is used up. Please try again tomorrow."
            recent.append(now)
            self.day_count += 1
            return True, ""
