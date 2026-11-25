import os
import re

from setuptools import setup, find_namespace_packages

HERE = os.path.dirname(os.path.abspath(__file__))

# read the version without importing LipidCalculator and its dependencies
with open(os.path.join(HERE, 'LipidCalculator', '_version.py')) as f:
    version = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", f.read()).group(1)

# the README is the project page on PyPI
with open(os.path.join(HERE, 'README.md'), encoding='utf-8') as f:
    long_description = f.read()

setup(
    name='LipidCalculator',
    version=version,
    url='https://github.com/yaza11/LipidCalculator',
    author='Yannick Zander',
    author_email='yannick.zander@gmail.com',
    description='Toolbox for dealing with Intact polar lipids (IPLs)',
    long_description=long_description,
    long_description_content_type='text/markdown',
    # code MIT, two data files derived from ArchLips, LMSD and MS-DIAL CC BY-NC 4.0 (structures/data/NOTICE.txt, shipped
    # next to the files; not in license_files, setuptools then warns that the data folder is no package)
    license='MIT AND CC-BY-NC-4.0',
    classifiers=[
        'Programming Language :: Python :: 3',
        'Operating System :: OS Independent',
        'Topic :: Scientific/Engineering :: Chemistry',
    ],
    python_requires='>=3.11',
    install_requires=['numpy', 'matplotlib', 'pandas', 'pillow', 'rdkit', 'tqdm', 'IsoSpecPy', 'scipy', 'pygoslin'],
    # formulas/table (formula database) is the only user of duckdb: pip install LipidCalculator[table]
    extras_require={'table': ['duckdb']},
    # namespace packages: also lists the data folders without __init__.py (chemistry/data, structures/data,
    # explorer/templates), otherwise setuptools warns that it will stop including their files
    packages=find_namespace_packages(include=['LipidCalculator', 'LipidCalculator.*'], exclude=['*.__pycache__']),
    include_package_data=True,  # data files listed in MANIFEST.in
    entry_points={'gui_scripts': ['lipidcalculator-gui = LipidCalculator.gui.app:main']},
)
