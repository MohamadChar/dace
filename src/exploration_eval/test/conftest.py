import os
import sys

# Let tests import helpers from each other (test_check_map_alignment uses test_ground_truth).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
