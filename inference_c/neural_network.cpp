#include "neural_network.hpp"

namespace Inference
{
    /// @brief Check if a string ends with a given suffix
    bool endsWith(const std::string &str, const std::string &suffix)
    {
        return str.size() >= suffix.size() &&
               str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
    }

    // TODO: Fonctionne sur Rpi, mais pas sur windows car utilise POSIX
    size_t NeuralNetwork::findCaseInsensitive(const std::string &baseTxt, const std::string &searchTxt)
    {
        const char *res = strcasestr(baseTxt.c_str(), searchTxt.c_str());
        if (res)
        {
            return res - baseTxt.c_str();
        }
        return std::string::npos;
    }

    bool NeuralNetwork::getModelType(const std::string &modelPath)
    {
        if (findCaseInsensitive(modelPath, "mlp") != std::string::npos)
        {
            E_modelType = ModelType::MLP;
            return true;
        }

        if (findCaseInsensitive(modelPath, "cnn") != std::string::npos)
        {
            E_modelType = ModelType::CNN;
            return true;
        }

        return false;
    }

    bool NeuralNetwork::readLoadModelWeight(const std::string &modelPath)
    {
        std::ifstream ifs(modelPath);
        if (!ifs.is_open())
        {
            std::cerr << "Cannot open model file: " << modelPath << '\n';
            return false;
        }

        norm = Normalization{};
        denseLayers.clear();
        convLayers.clear();

        std::string name;
        while (ifs >> name)
        {
            if (name == "norm")
            {
                // get number of channels, average and standart variation for the model
                if (!(ifs >> norm.channels >> norm.avg >> norm.stdVariation))
                {
                    std::cerr << "Invalid norm line\n";
                    return false;
                }
                continue;
            }

            // Get the number of dimensions
            std::size_t nbDims = 0;
            if (!(ifs >> nbDims) || nbDims == 0)
            {
                std::cerr << "Invalid header for " << name << '\n';
                return false;
            }

            std::vector<std::size_t> dims(nbDims);
            // Get total value of dimension
            std::size_t total = 1;
            for (std::size_t &d : dims)
            {
                if (!(ifs >> d))
                {
                    std::cerr << "Invalid dimensions for " << name << '\n';
                    return false;
                }
                total *= d;
            }

            // Read all values to later store them in a weight and bias table
            std::vector<float> values(total);
            for (float &v : values)
            {
                if (!(ifs >> v))
                {
                    std::cerr << "Not enough values for " << name << '\n';
                    return false;
                }
            }

            // Get all the weight
            if (endsWith(name, ".weight"))
            {
                if (nbDims != 2)
                {
                    std::cerr << "Unsupported weight shape for " << name << '\n';
                    return false;
                }

                DenseLayer layer;
                layer.out = dims[0];
                layer.in = dims[1];

                if (!denseLayers.empty() && denseLayers.back().out != layer.in)
                {
                    std::cerr << "Dimension mismatch at " << name << '\n';
                    return false;
                }

                layer.weight = std::move(values);
                denseLayers.push_back(std::move(layer));
            }   
            // Get all the bias
            else if (endsWith(name, ".bias"))
            {
                if (denseLayers.empty() || !denseLayers.back().bias.empty() ||
                    nbDims != 1 || dims[0] != denseLayers.back().out)
                {
                    std::cerr << "Unexpected bias " << name << '\n';
                    return false;
                }
                denseLayers.back().bias = std::move(values);
            }
            else
            {
                std::cerr << "Unknown entry: " << name << '\n';
                return false;
            }
        }

        if (denseLayers.empty())
        {
            std::cerr << "No layer loaded\n";
            return false;
        }
        if (denseLayers.front().in != kImageSize)
        {
            std::cerr << "First layer input must be " << kImageSize << '\n';
            return false;
        }
        for (const DenseLayer &layer : denseLayers)
        {
            if (layer.bias.size() != layer.out)
            {
                std::cerr << "Missing bias for a layer\n";
                return false;
            }
        }

        return true;
    }

    std::vector<float> NeuralNetwork::forwardPropagation(const std::vector<float> &image)
    {
        if (image.size() != kImageSize || denseLayers.empty())
        {
            std::cerr << "Invalid image size or model not loaded\n";
            return {};
        }

        std::vector<float> x(kImageSize);
        for (std::size_t i = 0; i < kImageSize; ++i)
        {
            x[i] = (image[i] / 255.0f - norm.avg) / norm.stdVariation;
        }

        // Go through each dense layer
        for (std::size_t l = 0; l < denseLayers.size(); ++l)
        {
            const DenseLayer &layer = denseLayers[l];
            std::vector<float> y(layer.out);

            // y[o] = bias[o] + sum(W[o][i] * x[i])
            for (std::size_t o = 0; o < layer.out; ++o)
            {
                float sum = layer.bias[o];
                for (std::size_t i = 0; i < layer.in; ++i)
                {
                    sum += layer.weight[o * layer.in + i] * x[i];
                }

                // relu on every layer except the last one
                if (l < denseLayers.size() - 1 && sum < 0.0f)
                {
                    sum = 0.0f;
                }

                y[o] = sum;
            }

            x = std::move(y);
        }

        return x;
    }

    int NeuralNetwork::predict(const std::vector<float> &image)
    {
        const std::vector<float> logits = forwardPropagation(image);

        if (logits.empty())
            return -1;

        // Find the largest score
        auto maxIt = std::max_element(logits.begin(), logits.end());
        return static_cast<int>(std::distance(logits.begin(), maxIt));
    }

    /// @brief Print min / max / avg of a list of values
    static void printStats(const std::vector<float> &values)
    {
        if (values.empty())
        {
            std::cout << "-";
            return;
        }
        const auto [minIt, maxIt] = std::minmax_element(values.begin(), values.end());
        float sum = 0.0f;
        for (float v : values)
        {
            sum += v;
        }
        std::cout << "min=" << *minIt << " max=" << *maxIt << " avg=" << sum / values.size();
    }

    void NeuralNetwork::printModelInfo() const
    {
        const char *typeName = E_modelType == ModelType::MLP   ? "MLP"
                               : E_modelType == ModelType::CNN ? "CNN"
                                                               : "UNKNOWN";

        std::cout << "Type : " << typeName << '\n'
                  << "Normalization : channels=" << norm.channels
                  << " avg=" << norm.avg << " std=" << norm.stdVariation << '\n';

        std::size_t totalParams = 0;

        for (std::size_t l = 0; l < convLayers.size(); ++l)
        {
            const ConvLayer &layer = convLayers[l];

            std::cout << "Conv " << l << " : " << layer.inC << " -> " << layer.outC
                      << " (stride=" << layer.stride << ", pad=" << layer.pad << ")\n"
                      << "    weight[" << layer.weight.size() << "] ";

            printStats(layer.weight);
            std::cout << "\n    bias[" << layer.bias.size() << "]   ";

            printStats(layer.bias);

            std::cout << '\n';

            totalParams += layer.weight.size() + layer.bias.size();
        }

        for (std::size_t l = 0; l < denseLayers.size(); ++l)
        {
            const DenseLayer &layer = denseLayers[l];
            const bool isLast = l + 1 == denseLayers.size();

            std::cout << "Dense " << l << " : " << layer.in << " -> " << layer.out
                      << (isLast ? " (output)" : " + ReLU") << '\n'
                      << "    weight[" << layer.weight.size() << "] ";

            printStats(layer.weight);
            std::cout << "\n    bias[" << layer.bias.size() << "]   ";

            printStats(layer.bias);

            std::cout << '\n';

            totalParams += layer.weight.size() + layer.bias.size();
        }

        if (convLayers.empty() && denseLayers.empty())
        {
            std::cout << "No layer loaded\n";
        }
        std::cout << "Total parameters : " << totalParams;
    }
}
