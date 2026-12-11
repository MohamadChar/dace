"""Stands in for 'ros2 service call .../cancel_goal': prints its arguments and exits."""
import sys
print('cancel', sys.argv[1:], flush=True)
