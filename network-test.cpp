/******************************************************************************//**
 * @file
 * @brief Unit tests for network.h, run by ctest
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
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <format>
#include <iterator>
#include <print>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using backprop::Network;
using Values = std::vector<double>;

/// Training data: pairs of input values and the output expected for them
const std::vector<std::pair<Values, Values>> TRAINING_DATA
{
    // OR, AND, XOR
    {{0, 0}, {0, 0, 0}},
    {{0, 1}, {1, 0, 1}},
    {{1, 0}, {1, 0, 1}},
    {{1, 1}, {1, 1, 0}},
};

/**
 * @brief Ends the running test with an error message if a condition does not hold.
 * @param condition the condition to check
 * @param message what is wrong if it does not hold
 * @param location place of the check, for the message
 * @throws std::runtime_error if the condition does not hold
 */
void Check(bool condition, std::string_view message,
           const std::source_location &location = std::source_location::current())
{
    if(!condition)
    {
        throw std::runtime_error(std::format("{}:{}: {}", location.file_name(), location.line(), message));
    }
}

/**
 * @brief Checks that a function throws std::invalid_argument.
 * @param function called without parameters
 * @param what the call that must be rejected, for the message
 * @param location place of the check, for the message
 */
template<typename Function>
void CheckRejected(Function function, std::string_view what,
                   const std::source_location &location = std::source_location::current())
{
    bool rejected = false;
    try
    {
        function();
    }
    catch(const std::invalid_argument &)
    {
        rejected = true;
    }
    Check(rejected, std::format("not rejected: {}", what), location);
}

/// Creates a network whose start weights depend only on the seed.
Network CreateNetwork(unsigned int seed, const std::vector<std::size_t> &layerSizes)
{
    srand(seed);
    return Network{layerSizes};
}

/// Trains a network like the example in main.cpp: all inputs in turn, with a slowly shrinking learning rate.
void Train(Network &network, int passes)
{
    double gamma = 0.3;
    for(int i=0; i<passes; i++)
    {
        for(const auto & [input, expected] : TRAINING_DATA)
        {
            network.FeedForward(input);
            network.BackPropagation(expected, gamma);
        }
        gamma *= 0.9999;
    }
}

/// Output of a network for all inputs of the training data, one after the other
Values AllOutputs(Network &network)
{
    Values outputs;
    for(const auto & [input, expected] : TRAINING_DATA)
    {
        const auto result = network.FeedForward(input);
        outputs.insert(outputs.end(), result.begin(), result.end());
    }
    return outputs;
}

/**
 * @brief Second implementation of the network, trained with the numerical gradient instead of backpropagation.
 *
 * It draws the same start weights as Network if rand() was seeded with the same value.
 */
class NumericalNetwork
{
public:
    explicit NumericalNetwork(const std::vector<std::size_t> &layerSizes)
    {
        for(std::size_t l=1; l<layerSizes.size(); l++)
        {
            Layer layer(layerSizes[l], Values(layerSizes[l-1] + 1));
            for(auto & neuron : layer)
            {
                // the last value is the bias, which starts at 0
                for(std::size_t i=0; i<layerSizes[l-1]; i++)
                {
                    neuron[i] = Network::START_WEIGHT_LIMIT*(RAND_MAX - 2.0*rand())/RAND_MAX;
                }
            }
            m_Layers.push_back(layer);
        }
    }
    /// Computes the output of the network.
    Values FeedForward(Values values) const
    {
        for(const auto & layer : m_Layers)
        {
            Values outputs;
            for(const auto & neuron : layer)
            {
                double net = neuron.back();
                for(std::size_t i=0; i<values.size(); i++)
                {
                    net += neuron[i]*values[i];
                }
                outputs.push_back(1/(1 + std::exp(-net)));
            }
            values = outputs;
        }
        return values;
    }
    /// Moves every weight and bias against the slope of the error, measured by changing that value a little.
    void Train(const Values &input, const Values &expected, double gamma)
    {
        constexpr double STEP = 1e-5;
        auto newLayers = m_Layers;
        for(std::size_t l=0; l<m_Layers.size(); l++)
        {
            for(std::size_t n=0; n<m_Layers[l].size(); n++)
            {
                for(std::size_t i=0; i<m_Layers[l][n].size(); i++)
                {
                    double &weight = m_Layers[l][n][i];
                    const double original = weight;
                    weight = original + STEP;
                    const double errorAbove = Error(input, expected);
                    weight = original - STEP;
                    const double errorBelow = Error(input, expected);
                    weight = original;
                    newLayers[l][n][i] = original - gamma*(errorAbove - errorBelow)/(2*STEP);
                }
            }
        }
        m_Layers = newLayers;
    }
private:
    /// One list per neuron: the weights of its incoming connections, followed by its bias
    using Layer = std::vector<Values>;

    /// Error function that backpropagation minimizes: half the sum of the squared differences
    double Error(const Values &input, const Values &expected) const
    {
        const auto outputs = FeedForward(input);
        double sum = 0;
        for(std::size_t i=0; i<outputs.size(); i++)
        {
            sum += (expected[i] - outputs[i])*(expected[i] - outputs[i]);
        }
        return sum/2;
    }

    std::vector<Layer> m_Layers; ///< Hidden layers and output layer; the input layer has no weights
};

/// Checks that two networks compute the same output, apart from rounding.
void CheckSameOutput(Network &network, const NumericalNetwork &numerical, const Values &input,
                     std::string_view when)
{
    constexpr double TOLERANCE = 1e-8;
    const auto actual = network.FeedForward(input);
    const auto expected = numerical.FeedForward(input);
    Check(actual.size() == expected.size(), "wrong number of output values");
    for(std::size_t i=0; i<actual.size(); i++)
    {
        Check(std::abs(actual[i] - expected[i]) < TOLERANCE,
              std::format("{}: output {} is {}, expected {}", when, i, actual[i], expected[i]));
    }
}

/// The weight and bias changes made by BackPropagation() match the numerical gradient.
void TestGradient()
{
    const std::vector<std::vector<std::size_t>> shapes{{1, 1}, {3, 2}, {2, 4, 3}, {3, 4, 2, 3}, {2, 3, 1, 4, 2}};
    auto randomValue = [](double min, double max){ return min + (max - min)*rand()/RAND_MAX; };
    for(const auto & layerSizes : shapes)
    {
        for(unsigned int seed=1; seed<=20; seed++)
        {
            auto network = CreateNetwork(seed, layerSizes);
            srand(seed);
            NumericalNetwork numerical{layerSizes};
            // several steps, so that later ones start from a bias other than 0
            for(int step=0; step<10; step++)
            {
                Values input(layerSizes.front());
                for(auto & value : input)
                {
                    value = randomValue(-2, 2);
                }
                Values expected(layerSizes.back());
                for(auto & value : expected)
                {
                    value = randomValue(0, 1);
                }
                CheckSameOutput(network, numerical, input,
                                std::format("{} layers, seed {}, after {} steps", layerSizes.size(), seed, step));
                const double gamma = randomValue(0.1, 2);
                network.BackPropagation(expected, gamma);
                numerical.Train(input, expected, gamma);
            }
        }
    }
}

/// The example network learns OR, AND and XOR, whatever its start weights are.
void TestLearning()
{
    constexpr unsigned int SEED_COUNT = 100;
    // enough for all start weights: of 1000 seeds, the slowest one needed 1150 passes
    constexpr int PASS_COUNT = 2000;
    // the expected values are 0 and 1: closer than this means on the right side of the middle
    constexpr double MAX_DEVIATION = 0.5;
    std::string stuckSeeds;
    for(unsigned int seed=1; seed<=SEED_COUNT; seed++)
    {
        auto network = CreateNetwork(seed, {2, 4, 3});
        Train(network, PASS_COUNT);
        bool learned = true;
        for(const auto & [input, expected] : TRAINING_DATA)
        {
            const auto outputs = network.FeedForward(input);
            for(std::size_t i=0; i<expected.size(); i++)
            {
                learned = learned && std::abs(outputs[i] - expected[i]) < MAX_DEVIATION;
            }
        }
        if(!learned)
        {
            stuckSeeds += std::format(" {}", seed);
        }
    }
    Check(stuckSeeds.empty(), std::format("not learned with the seeds{}", stuckSeeds));
}

/// The same seed gives the same results, another seed gives other ones.
void TestSeed()
{
    auto first = CreateNetwork(1, {2, 4, 3});
    auto same = CreateNetwork(1, {2, 4, 3});
    auto other = CreateNetwork(2, {2, 4, 3});
    Check(AllOutputs(first) == AllOutputs(same), "same seed, different start weights");
    Check(AllOutputs(first) != AllOutputs(other), "different seeds, same start weights");
    Train(first, 100);
    Train(same, 100);
    Check(AllOutputs(first) == AllOutputs(same), "same seed, different results after the training");
}

/// A copied or assigned network works independently of the original.
void TestCopy()
{
    auto original = CreateNetwork(1, {2, 4, 3});
    Train(original, 100);
    const auto before = AllOutputs(original);

    Network copy{original};
    Check(AllOutputs(copy) == before, "the copy differs from the original");
    Train(copy, 100);
    const auto trained = AllOutputs(copy);
    Check(trained != before, "training the copy has no effect");
    Check(AllOutputs(original) == before, "training the copy changed the original");
    Train(original, 100);
    Check(AllOutputs(original) == trained, "the original learns differently from its copy");

    // a copy made between the two halves of a training step can finish that step
    original.FeedForward({0, 1});
    Network halfway{original};
    original.BackPropagation({1, 0, 1}, 0.3);
    halfway.BackPropagation({1, 0, 1}, 0.3);
    Check(AllOutputs(halfway) == AllOutputs(original), "a copy made after FeedForward() learns differently");

    Network assigned{{5, 1}};
    {
        auto temporary = CreateNetwork(2, {2, 4, 3});
        const auto expected = AllOutputs(temporary);
        assigned = temporary;
        Train(temporary, 100);
        Check(AllOutputs(assigned) == expected, "training the original changed the assigned network");
    }
    // the original is gone now
    Train(assigned, 100);
    auto reference = CreateNetwork(2, {2, 4, 3});
    Train(reference, 100);
    Check(AllOutputs(assigned) == AllOutputs(reference), "the assigned network needs the original");
}

/// Wrong sizes are rejected, and a rejected call leaves the network unchanged.
void TestSizes()
{
    CheckRejected([]{ Network{std::vector<std::size_t>{}}; }, "no layers");
    CheckRejected([]{ Network{std::vector<std::size_t>{2}}; }, "one layer");
    CheckRejected([]{ Network{{0, 4, 3}}; }, "empty input layer");
    CheckRejected([]{ Network{{2, 0, 3}}; }, "empty hidden layer");
    CheckRejected([]{ Network{{2, 4, 0}}; }, "empty output layer");

    auto network = CreateNetwork(1, {2, 4, 3});
    auto untouched = network;
    network.FeedForward({0, 1});
    untouched.FeedForward({0, 1});
    CheckRejected([&]{ network.FeedForward({}); }, "no input values");
    CheckRejected([&]{ network.FeedForward({1}); }, "too few input values");
    CheckRejected([&]{ network.FeedForward({1, 1, 1}); }, "too many input values");
    CheckRejected([&]{ network.BackPropagation({}, 0.3); }, "no output values");
    CheckRejected([&]{ network.BackPropagation({1, 0}, 0.3); }, "too few output values");
    CheckRejected([&]{ network.BackPropagation({1, 0, 1, 0}, 0.3); }, "too many output values");
    // finish the step begun above: it works on the state that the rejected calls must not touch
    network.BackPropagation({1, 0, 1}, 0.3);
    untouched.BackPropagation({1, 0, 1}, 0.3);
    Check(AllOutputs(network) == AllOutputs(untouched), "a rejected call changed the network");
}

/// All tests, by name
constexpr std::pair<std::string_view, void(*)()> TESTS[]
{
    {"gradient", TestGradient},
    {"learning", TestLearning},
    {"seed", TestSeed},
    {"copy", TestCopy},
    {"sizes", TestSizes},
};
static_assert(std::size(TESTS) == TEST_COUNT, "the list of tests in CMakeLists.txt does not match TESTS");

/**
 * @brief Runs the test named by the first argument, or all tests without one.
 * @return 0 if all of them passed, otherwise 1
 */
int main(int argc, char **argv)
{
    const std::string_view wanted = argc > 1 ? argv[1] : "";
    int runCount = 0;
    int failedCount = 0;
    for(const auto & [name, test] : TESTS)
    {
        if(!wanted.empty() && wanted != name)
        {
            continue;
        }
        runCount++;
        try
        {
            test();
            std::println("passed: {}", name);
        }
        catch(const std::exception &e)
        {
            failedCount++;
            std::println("FAILED: {}: {}", name, e.what());
        }
    }
    if(runCount == 0)
    {
        std::println("no test named \"{}\"", wanted);
    }
    return runCount > 0 && failedCount == 0 ? 0 : 1;
}
