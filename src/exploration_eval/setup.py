import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'exploration_eval'

# Install worlds/<key>/world.yaml and the generated worlds/<key>/gt/* (rebuild after sdf_to_gt)
world_files = [(os.path.join('share', package_name, os.path.dirname(p)), [p])
               for p in glob('worlds/*/world.yaml')]
for d in glob('worlds/*/gt'):
    files = [f for f in glob(os.path.join(d, '*')) if os.path.isfile(f)]
    if files:
        world_files.append((os.path.join('share', package_name, d), files))

setup(
    name=package_name,
    version='0.2.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/experiments', glob('experiments/*.yaml')),
    ] + world_files,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='TODO',
    maintainer_email='todo@todo.todo',
    description='Evaluation framework for multi-robot frontier exploration',
    license='TODO',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'sdf_to_gt = exploration_eval.sdf_to_gt:main',
            'check_map_alignment = exploration_eval.check_map_alignment:main',
            'metrics_logger = exploration_eval.metrics_logger:main',
            'run_batch = exploration_eval.run_batch:main',
            'analyze = exploration_eval.analyze:main',
            'gen_world = exploration_eval.world_gen:main',
        ],
    },
)
