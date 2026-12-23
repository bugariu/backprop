backprop
==========

about
-----
backprop is a small feed-forward neural network with backpropagation, written
in C++14 with Qt containers. The network is a single header, `network.h`; the
number of layers and their sizes are free to choose, the hidden and output
neurons use the sigmoid function.

The example in `main.cpp` trains a network with two inputs, four hidden neurons
and three outputs to compute OR, AND and XOR. The start weights are random, so
the training can get stuck; if the results are wrong, run it again.

development
-----------
Development is done by following the branching model described here: http://nvie.com/posts/a-successful-git-branching-model/

license
-------
GNU General Public License, version 2 or (at your option) any later version.
The full text is in [LICENSE.md](LICENSE.md).
