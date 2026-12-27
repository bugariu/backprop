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

#include <QVector>
#include <cmath>

namespace backprop
{

/**
 * @brief Fully connected feed-forward network, trained with backpropagation.
 *
 * Every neuron is connected to all neurons of the layer before it. Hidden and output neurons use the sigmoid
 * function, so all outputs lie between 0 and 1. The neurons have no bias.
 *
 * One training step is a call of FeedForward() with the input values, followed by a call of BackPropagation() with
 * the output values expected for them.
 *
 * @warning Do not copy a network: the copy shares its neurons with the original, and both delete them.
 */
class Network
{

private:

    /**
     * @brief A single neuron, together with the weights of its incoming connections.
     *
     * The neurons of the input layer have no predecessors; only their #m_Output is used.
     */
    class Neuron
    {
        /// Start weights are drawn from [-limit, limit]. Large ones saturate the sigmoid, and the training gets stuck.
        static constexpr double START_WEIGHT_LIMIT = 0.5;
    public:
        double              m_Output{0};    ///< Output value: f(#m_Net), or the input value in the input layer
        double              m_Net{0};       ///< Weighted sum of the predecessors' outputs
        double              m_Error{0};     ///< Error term (delta) of the last backpropagation
        QVector<Neuron *>   m_Predecessors; ///< Neurons of the previous layer, not owned
        QVector<double>     m_Weights;      ///< Weights in use, one per predecessor
        QVector<double>     m_NewWeights;   ///< Weights computed by the current step, see SetNewWeights()
        /// Creates a neuron without predecessors, as used in the input layer.
        Neuron() = default;
        /**
         * @brief Creates a neuron with random start weights.
         *
         * The weights are drawn with rand(); seed it with srand() to get different weights in every run.
         * @param predecessors all neurons of the previous layer
         */
        Neuron(const QVector<Neuron *> &predecessors):
            m_Predecessors(predecessors)
        {
            m_NewWeights.resize(predecessors.size());
            m_Weights.resize(predecessors.size());
            for(auto & it : m_NewWeights)
            {
                it = START_WEIGHT_LIMIT*(RAND_MAX -2.0*rand())/RAND_MAX;
            }
            SetNewWeights();
        }
        /**
         * @brief Computes #m_Net and #m_Output from the outputs of the predecessors.
         */
        void FeedForward()
        {
            m_Error = 0;
            m_Net = 0;
            for(int i = 0; i< m_Weights.size(); i++)
            {
                m_Net += m_Weights[i]*m_Predecessors[i]->m_Output;
            }
            m_Output = f(m_Net);
        }
        /**
         * @brief Computes the error term and, from it, the new weights.
         *
         * The new weights only take effect with SetNewWeights().
         * @param outputError output neuron: expected minus actual output;
         *                    hidden neuron: sum of the WeightedError() of all successors
         * @param gamma learning rate
         */
        void BackPropagation(double outputError, double gamma)
        {
            m_Error = df(m_Net)*outputError;
            BackPropAdjust(m_Error, gamma);
        }
        /**
         * @brief Puts the weights computed by BackPropagation() into use.
         */
        void SetNewWeights()
        {
            m_Weights = m_NewWeights;
        }
        /**
         * @brief Share of this neuron's error that is passed back to a predecessor.
         * @param idx index of the predecessor
         * @return error term times the weight of the connection to that predecessor
         */
        double WeightedError(int idx)
        {
            return m_Error*m_Weights[idx];
        }
    private:
        /**
         * @brief Activation function: the sigmoid 1/(1+exp(-x)).
         * @param x weighted sum of the inputs
         * @return value between 0 and 1
         */
        double f(double x)
        {
            return 1.0/(1+exp(-x));
        }
        /**
         * @brief Derivative of the activation function: f(x)*(1-f(x)).
         * @param x weighted sum of the inputs
         * @return slope of f() at x
         */
        double df(double x)
        {
            auto tmp = f(x);
            return tmp*(1-tmp);
        }
        /**
         * @brief Computes the new weights: weight + gamma * delta * output of the predecessor.
         * @param delta error term of this neuron
         * @param gamma learning rate
         */
        void BackPropAdjust(double delta, double gamma)
        {
            for(int i=0; i< m_NewWeights.size(); i++)
            {
                m_NewWeights[i] = m_Weights[i] + gamma*delta*m_Predecessors[i]->m_Output;
            }
        }
    };
public:
    /**
     * @brief Creates a network with random start weights.
     *
     * The weights are drawn with rand(); seed it with srand() to get different weights in every run.
     * @param layerSizes number of neurons per layer, from the input to the output layer. At least two layers are
     *                   needed; this is not checked.
     */
    Network(const QVector<int> &layerSizes)
    {
        /// @todo check for at least one layer.
        // create input layer
        int inputLayerSize = layerSizes[0];
        m_InputLayer.resize(inputLayerSize);
        for (auto & it : m_InputLayer)
        {
            it = new Neuron;
        }
        // create layers
        m_Layers.resize(layerSizes.size()-1);
        for(int i=0; i<layerSizes.size()-1; i++)
        {
            /// @todo check for at least one neuron.
            QVector<Neuron *> layer;
            layer.resize(layerSizes[i+1]);
            for(auto & it : layer)
            {
                if(i == 0)
                {
                    // first layer
                    it = new Neuron{m_InputLayer};
                }
                else
                {
                    it = new Neuron{m_Layers[i-1]};
                }
            }
            m_Layers[i] = layer;
        }
    }
    /**
     * @brief Deletes all neurons.
     */
    ~Network()
    {
        qDeleteAll(m_InputLayer);
        for(auto & it : m_Layers)
        {
            qDeleteAll(it);
        }
    }
    /**
     * @brief Computes the output of the network.
     * @param inputValues one value per input neuron; the number is not checked
     * @return one value between 0 and 1 per output neuron
     */
    QVector<double> FeedForward(const QVector<double> &inputValues)
    {
        /// @todo check number of inputs == input layer size
        // set input layer
        for(int i=0; i<inputValues.size(); i++)
        {
            m_InputLayer[i]->m_Output = inputValues[i];
        }
        // iterate through layers and compute output
        for(auto & layer : m_Layers)
        {
            for(auto & neuron : layer)
            {
                neuron->FeedForward();
            }
        }
        // set result
        QVector<double> result;
        result.resize(m_Layers.last().size());
        for(int i=0; i<result.size(); i++)
        {
            result[i] = m_Layers.last()[i]->m_Output;
        }
        return result;
    }
    /**
     * @brief Adjusts all weights so that the output gets closer to the expected values.
     *
     * Works on the state left by the last FeedForward(), so call that with the matching input values first.
     * @param outputValues expected output, one value per output neuron; the number is not checked
     * @param gamma learning rate: the size of the training step
     */
    void BackPropagation(const QVector<double> &outputValues, double gamma)
    {
        /// @todo check number of outputs == output layer size
        for(int i=0; i<m_Layers.size(); i++)
        {
            auto layer = m_Layers[m_Layers.size() - i - 1];
            if(i==0)
            {
                // last layer
                for(int n = 0; n < layer.size(); n++)
                {
                    layer[n]->BackPropagation(outputValues[n]-layer[n]->m_Output, gamma);
                }
            }
            else
            {
                // not last layer
                auto successor = m_Layers[m_Layers.size() - i];
                for(int n = 0; n < layer.size(); n++)
                {
                    double sum = 0;
                    for(int k=0; k<successor.size(); k++)
                    {
                        sum += successor[k]->WeightedError(n);
                    }
                    layer[n]->BackPropagation(sum, gamma);
                }
            }
        }
        // switch to the new weights only now: the errors above are computed with the old ones
        for(auto & it1 : m_Layers)
        {
            for(auto & it2 : it1)
            {
                it2->SetNewWeights();
            }
        }
    }

private:
    QVector<QVector<Neuron *>>  m_Layers;       ///< Hidden layers, then the output layer as the last one; owned
    QVector<Neuron *>           m_InputLayer;   ///< Input layer, owned
};

} // namespace backprop

#endif // BACKPROP_NETWORK_H
