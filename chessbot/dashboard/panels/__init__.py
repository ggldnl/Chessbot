"""
The tabs of the dashboard, each in its own module (see dashboard.py).
"""


class Panel:
    # Base class of the tabs. On its own it shows nothing

    name = None

    def state(self):
        return None

    def feeds(self):
        return {}

    def routes(self, blueprint):
        pass
