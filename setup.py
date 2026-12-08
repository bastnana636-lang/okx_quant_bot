import os
import subprocess
import sys

import numpy as np
from Cython.Build import cythonize
from setuptools import find_packages, setup
from setuptools.command.build_ext import build_ext

is_posix = os.name == "posix"


class BuildExt(build_ext):
    def build_extensions(self):
        if os.name != "nt" and "-Wstrict-prototypes" in self.compiler.compiler_so:
            self.compiler.compiler_so.remove("-Wstrict-prototypes")
        super().build_extensions()


def main():
    cpu_count = os.cpu_count() or 8
    version = "20260729"
    packages = find_packages(include=["hummingbot", "hummingbot.*"])
    package_data = {
        "hummingbot": [
            "core/cpp/*",
            "VERSION",
            "templates/*TEMPLATE.yml",
        ],
    }
    install_requires = [
        "aiohttp>=3.8.5,<3.14",
        "async-timeout>=4.0.2,<5",
        "base58>=2.1.1",
        "bidict>=0.22.1",
        "Brotli>=1.2.0",
        "cachetools>=5.3.1",
        "cryptography>=41.0.2",
        "numpy>=2.2.6",
        "pandas>=2.3.2",
        "prompt_toolkit>=3.0.39",
        "psutil>=5.9.5",
        "pycryptodome>=3.19.0",
        "pydantic>=2",
        "pyjwt>=2.3.0",
        "pyperclip>=1.8.2",
        "PyYAML>=6.0",
        "requests>=2.31.0",
        "ruamel.yaml>=0.18.0",
        "scipy>=1.11.1",
        "six>=1.16.0",
        "sqlalchemy>=1.4.49",
        "tabulate==0.9.0",
        "tqdm>=4.67.1",
        "typer>=0.9.0",
        "ujson>=5.7.0",
    ]
    extras_require = {
        "research": [
            "matplotlib>=3.8",
            "numba>=0.61.2",
            "scikit-learn>=1.4",
        ],
        "dev": [
            "aioresponses>=0.7.4",
            "aiounittest>=1.4.2",
            "coverage>=7.2.7",
            "pytest>=7.4.0",
            "pytest-asyncio>=0.16.0",
            "pytest-timeout>=2.1.0",
        ],
    }

    extra_compile_args = []
    extra_link_args = []

    if is_posix:
        os_name = subprocess.check_output("uname").decode("utf8")
        if "Darwin" in os_name:
            extra_compile_args.extend(["-stdlib=libc++", "-std=c++11"])
            extra_link_args.extend(["-stdlib=libc++", "-std=c++11"])
        else:
            extra_compile_args.append("-std=c++11")
            extra_link_args.append("-std=c++11")

    if os.environ.get("WITHOUT_CYTHON_OPTIMIZATIONS"):
        extra_compile_args.append("-O0")

    cython_kwargs = {
        "language": "c++",
        "language_level": 3,
    }
    if is_posix:
        cython_kwargs["nthreads"] = cpu_count

    cython_sources = ["hummingbot/**/*.pyx"]

    compiler_directives = {
        "annotation_typing": False,
    }
    if os.environ.get("WITHOUT_CYTHON_OPTIMIZATIONS"):
        compiler_directives.update({
            "optimize.use_switch": False,
            "optimize.unpack_method_calls": False,
        })

    if "DEV_MODE" in os.environ:
        version += ".dev1"
        package_data[""] = ["*.pxd", "*.pyx", "*.h"]
        package_data["hummingbot"].append("core/cpp/*.cpp")

    if len(sys.argv) > 1 and sys.argv[1] == "build_ext" and is_posix:
        sys.argv.append(f"--parallel={cpu_count}")

    extensions = cythonize(
        cython_sources,
        compiler_directives=compiler_directives,
        **cython_kwargs,
    )

    for ext in extensions:
        ext.extra_compile_args = extra_compile_args
        ext.extra_link_args = extra_link_args

    setup(
        name="banot",
        version=version,
        description="Banot - Slim OKX Perpetual Quantitative Trading System",
        license="Apache 2.0",
        python_requires=">=3.10.12",
        packages=packages,
        package_data=package_data,
        install_requires=install_requires,
        extras_require=extras_require,
        ext_modules=extensions,
        include_dirs=[np.get_include()],
        entry_points={
            "console_scripts": [
                "banot=hummingbot.cli.main:main",
                "hbot=hummingbot.cli.main:main",
            ],
        },
        cmdclass={"build_ext": BuildExt},
    )


if __name__ == "__main__":
    main()
