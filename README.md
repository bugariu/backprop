backprop
==========

about
-----
backprop is a small feed-forward neural network with backpropagation, written
in C++23 with Qt containers. The network is a single header, `network.h`; the
number of layers and their sizes are free to choose, the hidden and output
neurons use the sigmoid function.

The example in `main.cpp` trains a network with two inputs, four hidden neurons
and three outputs to compute OR, AND and XOR. The start weights are random, so
the training can get stuck; if the results are wrong, run it again.

build
-----
Needed are CMake 3.28 or newer, a compiler with C++23 support and Qt 6 (Core).

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build
    ./build/backprop

If Qt is not installed system-wide, add `-DCMAKE_PREFIX_PATH=<path to Qt>` to the
first command.

development
-----------
Development follows the [GitHub flow](https://docs.github.com/en/get-started/using-github/github-flow):
`master` is the only long-lived branch. Every change is made on a branch of its
own and gets into `master` through a pull request.

license
-------
GNU General Public License, version 2 or (at your option) any later version.
The full text is in [LICENSE.md](LICENSE.md).
