"""
Status line: what the robot is doing or waiting for, shown at the top of the dashboard.

Any block can set it with say(), every change is logged too.
"""

import logging

log = logging.getLogger(__name__)

text = ""  # the current status line


def say(line, level=logging.INFO):
    # Set the status line, logged only if it changed
    global text
    if line != text:
        text = line
        log.log(level, line)
