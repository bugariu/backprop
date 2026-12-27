/******************************************************************************//**
 * @file
 * @brief Feed-forward neural network with backpropagation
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

#ifndef BACKPROP_NETWORK_H
#define BACKPROP_NETWORK_H

#include <version>
#if !defined(__cpp_lib_ranges_zip) || !defined(__cpp_lib_ranges_to_container)
#error "network.h needs C++23, including std::views::zip, std::views::adjacent and std::ranges::to"
#endif

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <ranges>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace backprop
{

/**
 * @brief Fully connected feed-forward network, trained with backpropagation.
 *
 * Every neuron is connected to all neurons of the layer before it. Hidden and output neurons use the sigmoid
 * function, so all outputs lie between 0 and 1. Each of them also has a bias, a trained value that is added to its
 * weighted sum.
 *
 * One training step is a call of FeedForward() with the input values, followed by a call of BackPropagation() with
 * the output values expected for them.
 *
 * A copy of a network is independent of the original. A network that was moved from, or whose assignment threw
 * std::bad_alloc, can only be assigned to or destroyed.
 */
class Network
{

private:

    /**
     * @brief A single neuron, together with its bias and the weights of its incoming connections.
     *
     * The neurons of the input layer have no predecessors; only their #m_Output is used. A neuron does not know its
     * predecessors: the functions that need them get the previous layer as a parameter.
     */
    class Neuron
    {
        /// Start weights are drawn from [-limit, limit]. Large ones saturate the sigmoid, and the training gets stuck.
        static constexpr double START_WEIGHT_LIMIT = 0.5;
    public:
        double              m_Output{0};    ///< Output value: f(#m_Net), or the input value in the input layer
        double              m_Net{0};       ///< Bias plus the weighted sum of the predecessors' outputs
        double              m_Error{0};     ///< Error term (delta) of the last backpropagation
        std::vector<double> m_Weights;      ///< Weights in use, one per predecessor
        std::vector<double> m_NewWeights;   ///< Weights computed by the current step, see SetNewWeights()
        double              m_Bias{0};      ///< Bias in use: works like a weight whose input is always 1
        double              m_NewBias{0};   ///< Bias computed by the current step, see SetNewWeights()
        /// Creates a neuron without predecessors, as used in the input layer.
        Neuron() = default;
        /**
         * @brief Creates a neuron with random start weights and the bias 0.
         *
         * The weights are drawn with rand(); seed it with srand() to get different weights in every run.
         * @param predecessorCount number of neurons in the previous layer
         */
        explicit Neuron(std::size_t predecessorCount):
            m_NewWeights(predecessorCount)
        {
            for(auto & it : m_NewWeights)
            {
                it = START_WEIGHT_LIMIT*(RAND_MAX -2.0*rand())/RAND_MAX;
            }
            SetNewWeights();
        }
        /**
         * @brief Computes #m_Net and #m_Output from the outputs of the predecessors.
         * @param predecessors all neurons of the previous layer
         */
        void FeedForward(const std::vector<Neuron> &predecessors)
        {
            m_Error = 0;
            m_Net = m_Bias;
            for(std::size_t i = 0; i< m_Weights.size(); i++)
            {
                m_Net += m_Weights[i]*predecessors[i].m_Output;
            }
            m_Output = f(m_Net);
        }
        /**
         * @brief Computes the error term and, from it, the new weights and the new bias.
         *
         * They only take effect with SetNewWeights().
         * @param outputError output neuron: expected minus actual output;
         *                    hidden neuron: sum of the WeightedError() of all successors
         * @param gamma learning rate
         * @param predecessors all neurons of the previous layer
         */
        void BackPropagation(double outputError, double gamma, const std::vector<Neuron> &predecessors)
        {
            m_Error = df(m_Net)*outputError;
            BackPropAdjust(m_Error, gamma, predecessors);
        }
        /**
         * @brief Puts the weights and the bias computed by BackPropagation() into use.
         */
        void SetNewWeights()
        {
            m_Weights = m_NewWeights;
            m_Bias = m_NewBias;
        }
        /**
         * @brief Share of this neuron's error that is passed back to a predecessor.
         * @param idx index of the predecessor
         * @return error term times the weight of the connection to that predecessor
         */
        double WeightedError(std::size_t idx) const
        {
            return m_Error*m_Weights[idx];
        }
    private:
        /**
         * @brief Activation function: the sigmoid 1/(1+exp(-x)).
         * @param x bias plus the weighted sum of the inputs
         * @return value between 0 and 1
         */
        double f(double x)
        {
            return 1.0/(1+exp(-x));
        }
        /**
         * @brief Derivative of the activation function: f(x)*(1-f(x)).
         * @param x bias plus the weighted sum of the inputs
         * @return slope of f() at x
         */
        double df(double x)
        {
            auto tmp = f(x);
            return tmp*(1-tmp);
        }
        /**
         * @brief Computes the new weights and the new bias.
         *
         * New weight: weight + gamma * delta * output of the predecessor; new bias: bias + gamma * delta.
         * @param delta error term of this neuron
         * @param gamma learning rate
         * @param predecessors all neurons of the previous layer
         */
        void BackPropAdjust(double delta, double gamma, const std::vector<Neuron> &predecessors)
        {
            for(std::size_t i=0; i< m_NewWeights.size(); i++)
            {
                m_NewWeights[i] = m_Weights[i] + gamma*delta*predecessors[i].m_Output;
            }
            m_NewBias = m_Bias + gamma*delta;
        }
    };
public:
    /**
     * @brief Creates a network with random start weights; every bias starts at 0.
     *
     * The weights are drawn with rand(); seed it with srand() to get different weights in every run.
     * @param layerSizes number of neurons per layer, from the input to the output layer; at least two layers with at
     *                   least one neuron each
     * @throws std::invalid_argument if there are too few layers or a layer has no neurons
     * @throws std::length_error or std::bad_alloc if a layer is too large for the memory
     */
    Network(const std::vector<std::size_t> &layerSizes)
    {
        // check before creating any neuron: a rejected network must not use up random numbers
        CheckLayerSizes(layerSizes);
        // create input layer
        m_Layers.emplace_back(layerSizes.front());
        // create the other layers
        for(std::size_t neuronCount : layerSizes | std::views::drop(1))
        {
            const auto predecessorCount = m_Layers.back().size();
            std::vector<Neuron> layer;
            layer.reserve(neuronCount);
            for(std::size_t n=0; n<neuronCount; n++)
            {
                // one by one, because every neuron draws its own start weights
                layer.emplace_back(predecessorCount);
            }
            m_Layers.push_back(std::move(layer));
        }
    }
    /**
     * @brief Computes the output of the network.
     * @param inputValues one value per input neuron
     * @return one value between 0 and 1 per output neuron
     * @throws std::invalid_argument if the number of values is wrong; the network stays unchanged
     */
    std::vector<double> FeedForward(const std::vector<double> &inputValues)
    {
        CheckValueCount("FeedForward", inputValues.size(), "input", m_Layers.front().size());
        // set input layer
        for(auto && [neuron, value] : std::views::zip(m_Layers.front(), inputValues))
        {
            neuron.m_Output = value;
        }
        // iterate through layers and compute output
        for(auto && [previous, layer] : m_Layers | std::views::pairwise)
        {
            for(auto & neuron : layer)
            {
                neuron.FeedForward(previous);
            }
        }
        return m_Layers.back() | std::views::transform(&Neuron::m_Output) | std::ranges::to<std::vector>();
    }
    /**
     * @brief Adjusts all weights and biases so that the output gets closer to the expected values.
     *
     * Works on the state left by the last FeedForward(), so call that with the matching input values first.
     * @param outputValues expected output, one value per output neuron
     * @param gamma learning rate: the size of the training step
     * @throws std::invalid_argument if the number of values is wrong; the network stays unchanged
     */
    void BackPropagation(const std::vector<double> &outputValues, double gamma)
    {
        CheckValueCount("BackPropagation", outputValues.size(), "output", m_Layers.back().size());
        // output layer
        for(auto && [neuron, expected] : std::views::zip(m_Layers.back(), outputValues))
        {
            neuron.BackPropagation(expected-neuron.m_Output, gamma, m_Layers[m_Layers.size()-2]);
        }
        // hidden layers, from the last one back to the first
        for(auto && [previous, layer, successors] : m_Layers | std::views::adjacent<3> | std::views::reverse)
        {
            for(std::size_t n=0; n<layer.size(); n++)
            {
                double error = 0;
                for(const auto & successor : successors)
                {
                    error += successor.WeightedError(n);
                }
                layer[n].BackPropagation(error, gamma, previous);
            }
        }
        // switch to the new weights only now: the errors above are computed with the old ones
        for(auto & layer : m_Layers)
        {
            for(auto & neuron : layer)
            {
                neuron.SetNewWeights();
            }
        }
    }

private:
    /// A network needs at least an input and an output layer.
    static constexpr std::size_t MIN_LAYER_COUNT = 2;

    /**
     * @brief Throws if a network cannot be built with these layer sizes.
     * @param layerSizes number of neurons per layer
     * @throws std::invalid_argument if there are too few layers or a layer has no neurons
     */
    static void CheckLayerSizes(const std::vector<std::size_t> &layerSizes)
    {
        if(layerSizes.size() < MIN_LAYER_COUNT)
        {
            throw std::invalid_argument(std::format("Network: {} layer(s), at least {} needed", layerSizes.size(),
                                                    MIN_LAYER_COUNT));
        }
        for(std::size_t i=0; i<layerSizes.size(); i++)
        {
            if(layerSizes[i] == 0)
            {
                throw std::invalid_argument(std::format("Network: layerSizes[{}] is 0, at least 1 needed", i));
            }
        }
    }
    /**
     * @brief Throws if the number of values does not match the number of neurons.
     * @param caller name of the called function, for the message
     * @param valueCount number of values passed
     * @param layerName name of the layer the values are for, for the message
     * @param neuronCount number of neurons in that layer
     * @throws std::invalid_argument if the numbers differ
     */
    static void CheckValueCount(std::string_view caller, std::size_t valueCount, std::string_view layerName,
                                std::size_t neuronCount)
    {
        if(valueCount != neuronCount)
        {
            throw std::invalid_argument(std::format("{}: {} value(s) for {} {} neuron(s)", caller, valueCount,
                                                    neuronCount, layerName));
        }
    }

    std::vector<std::vector<Neuron>> m_Layers; ///< Input layer, hidden layers and output layer, in this order
};

// a user-defined destructor or copy constructor would silently turn every move into a full copy
static_assert(std::is_nothrow_move_constructible_v<Network>, "moving a Network must not copy its neurons");

} // namespace backprop

#endif // BACKPROP_NETWORK_H
