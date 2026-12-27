backprop
==========

<img src="logo.svg" alt="backprop logo" width="160">

about
-----
backprop is a small feed-forward neural network with backpropagation, written
in C++23 with Qt containers. The network is a single header, `network.h`; the
number of layers and their sizes are free to choose, the hidden and output
neurons use the sigmoid function and have a bias.

The example in `main.cpp` trains a network with two inputs, four hidden neurons
and three outputs to compute OR, AND and XOR. The start weights are random, so
the results differ a little from run to run.

build
-----
Needed are CMake 3.28 or newer, a compiler with C++23 support and Qt 6 (Core).

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build
    ./build/backprop

If Qt is not installed system-wide, add `-DCMAKE_PREFIX_PATH=<path to Qt>` to the
first command.

usage
-----
Copy `network.h` into your project and link Qt 6 Core. The list passed to the
constructor holds the number of neurons per layer, from input to output.

    #include "network.h"
    #include <cstdlib>
    #include <ctime>

    srand(time(0));                             // the start weights come from rand()
    backprop::Network network{{2, 4, 3}};       // 2 inputs, 4 hidden neurons, 3 outputs

    // one training step; repeat it many times with all training data
    network.FeedForward({0, 1});                // input values
    network.BackPropagation({1, 0, 1}, 0.3);    // expected output, learning rate

    // use the trained network
    QVector<double> result = network.FeedForward({0, 1});

Good to know:

* All outputs lie between 0 and 1, so scale the expected values to that range.
* A network needs at least two layers with at least one neuron each, and exactly
  as many values as there are input or output neurons. Anything else throws a
  `std::invalid_argument`.
* Do not copy a `Network`; the copy shares its neurons with the original, and
  the program may crash when both are deleted.
* With very few hidden neurons the training can get stuck, depending on the start
  weights. With only two instead of four, the example did not learn all three
  functions in 1 of 1000 test runs.

documentation
-------------
The classes are documented in the source code. With Doxygen and Graphviz
installed, this creates `doc/html/index.html`:

    doxygen backprop.dox

development
-----------
Development follows the [GitHub flow](https://docs.github.com/en/get-started/using-github/github-flow):
`master` is the only long-lived branch. Every change is made on a branch of its
own and gets into `master` through a pull request.

license
-------
GNU General Public License, version 2 or (at your option) any later version.
The full text is in [LICENSE.md](LICENSE.md).
