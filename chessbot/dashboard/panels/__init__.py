"""
The tabs of the dashboard, one module each (see dashboard.py).
"""


class Panel:
    # A tab of the dashboard: the defaults show nothing

    name = None

    def state(self):
        return None

    def feeds(self):
        return {}

    def routes(self, blueprint):
        pass
