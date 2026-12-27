/******************************************************************************//**
 * @file
 * @brief Example: trains a network to compute OR, AND and XOR
 *
 * @copyright Copyright (C) by Doru Julian Bugariu
 * julian@bugariu.eu
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the
 * Free Software Foundation
 * 51 Franklin Street, Fifth Floor
 * Boston, MA 02110-1301, USA
 * http://www.fsf.org/about/contact.html
 *********************************************************************************/

#include "network.h"
#include <cstdlib>
#include <ctime>
#include <print>
#include <utility>
#include <vector>

/// Training data: pairs of input values and the output expected for them
std::vector<std::pair<std::vector<double>, std::vector<double>>> inputs
{
    // OR, AND, XOR
    {{0, 0}, {0, 0, 0}},
    {{0, 1}, {1, 0, 1}},
    {{1, 0}, {1, 0, 1}},
    {{1, 1}, {1, 1, 0}},
};

/**
 * @brief Trains the network with all inputs in turn, then prints a table with its output for each of them.
 *
 * The learning rate gamma shrinks by the factor dd after every pass.
 * @return 0
 */
int main()
{
    // the network draws its start weights with rand()
    srand(time(0));
    backprop::Network network{{2, 4, 3}};

    double gamma = 0.3;
    double dd = 0.9999;
    for(int i=0; i<10000; i++)
    {
        for(const auto & [input, expected] : inputs)
        {
            network.FeedForward(input);
            network.BackPropagation(expected, gamma);
        }
        gamma = gamma*dd;
    }
    std::println("in    OR     AND    XOR");
    for(const auto & [input, expected] : inputs)
    {
        auto result = network.FeedForward(input);
        std::println("{} {}   {:.3f}  {:.3f}  {:.3f}", input[0], input[1], result[0], result[1], result[2]);
    }
}
