from setuptools import setup
from Cython.Build import cythonize

setup(
    ext_modules = cythonize("JacobianAttemptDoublePendulumRK4.py")
)



'''
cd GyArbFiles
python setup.py build_ext --inplace
python -c "import JacobianAttemptDoublePendulumRK4"
'''