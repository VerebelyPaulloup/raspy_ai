#include "neural_network.hpp"

namespace Inference
{
    Image3D Conv2d::forward(const Image3D &input) const{
        const int height = input[0].size();
        const int width = input[0][0].size();
        const int k = kernel;
        const int p = pad;
        const int outHeight = height + 2*p-k+1;
        const int outWidth = width + 2*p-k+1;

        Image3D result(outC,std::vector<std::vector<float>>(outHeight,std::vector<float>(outWidth)));

        for (int o=0;o< (int)outC;o++){
            for (int i=0; i < outHeight;i++){
                for (int j=0;j < outWidth;j++){
                    float sum = bias[o];
                    for (int c=0;c< (int)inC;c++){
                        for (int ki=0;ki<k;ki++){
                            for (int kj=0;kj<k;kj++){
                                int y = i +ki -p;
                                int x =j +kj -p;
                                if (y >= 0 && y < height && x >=0 && x < width){
                                    sum += weight[((o*inC + c)*k+ki)*k+kj]* input[c][y][x];
                                }
                            }
                        }
                    }
                    result[o][i][j] = sum;
                }
            }
        }
        return result;
    }

    /// @brief Check if a string ends with a given suffix
    bool endsWith(const std::string &str, const std::string &suffix)
    {
        return str.size() >= suffix.size() &&
               str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
    }

    Image3D NeuralNetwork::maxPool(const Image3D &input)
    {
        const std::size_t outHeight = input[0].size() / kPoolSize;
        const std::size_t outWidth = input[0][0].size() / kPoolSize;

        Image3D result(input.size(), std::vector<std::vector<float>>(outHeight, std::vector<float>(outWidth)));

        for (std::size_t c = 0; c < input.size(); c++)
        {
            for (std::size_t i = 0; i < outHeight; i++)
            {
                for (std::size_t j = 0; j < outWidth; j++)
                {
                    float best = input[c][i * kPoolSize][j * kPoolSize];

                    for (std::size_t pi = 0; pi < kPoolSize; pi++)
                    {
                        for (std::size_t pj = 0; pj < kPoolSize; pj++)
                        {
                            best = std::max(best, input[c][i * kPoolSize + pi][j * kPoolSize + pj]);
                        }
                    }

                    result[c][i][j] = best;
                }
            }
        }

        return result;
    }

    std::vector<float> NeuralNetwork::flatten(const Image3D &input)
    {
        std::vector<float> result;

        for (const auto &channel : input)
        {
            for (const auto &row : channel)
            {
                result.insert(result.end(), row.begin(), row.end());
            }
        }

        return result;
    }

    std::vector<float> NeuralNetwork::dense(const DenseLayer &layer, const std::vector<float> &x)
    {
        std::vector<float> y(layer.out);

        // y[o] = bias[o] + sum(W[o][i] * x[i])
        for (std::size_t o = 0; o < layer.out; ++o)
        {
            float sum = layer.bias[o];
            for (std::size_t i = 0; i < layer.in; ++i)
            {
                sum += layer.weight[o * layer.in + i] * x[i];
            }
            y[o] = sum;
        }

        return y;
    }

    bool NeuralNetwork::checkModel() const
    {
        if (denseLayers.empty())
        {
            std::cerr << "No layer loaded\n";
            return false;
        }

        const std::size_t expectedConv = E_modelType == ModelType::CNN ? kConvCount : 0;
        if (convLayers.size() != expectedConv)
        {
            std::cerr << "Expected " << expectedConv << " convolutions, got " << convLayers.size() << '\n';
            return false;
        }

        // Follow the size of the data through the convolutions
        std::size_t channels = 1;
        std::size_t height = kImageHeight;
        std::size_t width = kImageWidth;
        for (const Conv2d &conv : convLayers)
        {
            if (conv.inC != channels || conv.bias.size() != conv.outC || conv.kernel == 0 ||
                conv.kernel > height + 2 * conv.pad || conv.kernel > width + 2 * conv.pad)
            {
                std::cerr << "Invalid convolution layer\n";
                return false;
            }
            channels = conv.outC;
            height = (height + 2 * conv.pad - conv.kernel + 1) / kPoolSize;
            width = (width + 2 * conv.pad - conv.kernel + 1) / kPoolSize;
        }

        std::size_t size = channels * height * width;
        for (const DenseLayer &layer : denseLayers)
        {
            if (layer.in != size || layer.bias.size() != layer.out)
            {
                std::cerr << "Invalid dense layer\n";
                return false;
            }
            size = layer.out;
        }

        if (size != kClassCount)
        {
            std::cerr << "Output size must be " << kClassCount << '\n';
            return false;
        }

        return true;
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
        bool lastIsConv = false;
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
                // 4 dimensions: convolution, 2 dimensions: dense
                if (nbDims == 4 && dims[2] == dims[3] && convLayers.size() < kConvCount && denseLayers.empty())
                {
                    Conv2d conv;
                    conv.outC = dims[0];
                    conv.inC = dims[1];
                    conv.kernel = dims[2];
                    conv.pad = kConvPadding[convLayers.size()];
                    conv.weight = std::move(values);
                    convLayers.push_back(std::move(conv));
                    lastIsConv = true;
                }
                else if (nbDims == 2)
                {
                    DenseLayer layer;
                    layer.out = dims[0];
                    layer.in = dims[1];
                    layer.weight = std::move(values);
                    denseLayers.push_back(std::move(layer));
                    lastIsConv = false;
                }
                else
                {
                    std::cerr << "Unsupported weight shape for " << name << '\n';
                    return false;
                }
            }
            // Get all the bias, it belongs to the last layer read
            else if (endsWith(name, ".bias"))
            {
                std::vector<float> *bias = nullptr;
                std::size_t expected = 0;
                if (lastIsConv && !convLayers.empty())
                {
                    bias = &convLayers.back().bias;
                    expected = convLayers.back().outC;
                }
                else if (!denseLayers.empty())
                {
                    bias = &denseLayers.back().bias;
                    expected = denseLayers.back().out;
                }

                if (bias == nullptr || !bias->empty() || nbDims != 1 || dims[0] != expected)
                {
                    std::cerr << "Unexpected bias " << name << '\n';
                    return false;
                }
                *bias = std::move(values);
            }
            else
            {
                std::cerr << "Unknown entry: " << name << '\n';
                return false;
            }
        }

        return checkModel();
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

        // CNN only: convolution, ReLU and max pooling (CNN.features)
        if (E_modelType == ModelType::CNN)
        {
            Image3D maps(1, std::vector<std::vector<float>>(kImageHeight));
            for (std::size_t i = 0; i < kImageHeight; ++i)
            {
                const auto row = x.begin() + i * kImageWidth;
                maps[0][i].assign(row, row + kImageWidth);
            }

            for (const Conv2d &conv : convLayers)
            {
                maps = conv.forward(maps);
                ReLu::apply(maps);
                maps = maxPool(maps);
            }

            x = flatten(maps);
        }

        // Go through each dense layer (CNN.classifier or MLP)
        for (std::size_t l = 0; l < denseLayers.size(); ++l)
        {
            x = dense(denseLayers[l], x);

            // relu on every layer except the last one
            if (l + 1 < denseLayers.size())
            {
                ReLu::apply(x);
            }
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
            const Conv2d &layer = convLayers[l];

            std::cout << "Conv " << l << " : " << layer.inC << " -> " << layer.outC
                      << " (kernel=" << layer.kernel << ", pad=" << layer.pad << ") + ReLU + MaxPool\n"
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
