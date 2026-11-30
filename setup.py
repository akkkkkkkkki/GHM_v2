from setuptools import find_packages, setup

setup(
    name="gen_hand",
    version="2.0.0",
    packages=find_packages(exclude=("tests", "tests.*")),
    description="GENHAND v2: Refactored Hand Motion Reconstruction, Infilling, and Generation",
)
