#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include <string>
#include <cstring>
#include <algorithm>
#include <vector>
#include <iostream>
#include <fstream>

namespace Inference
{
    /// @brief Image dimensions (1 channel, 28x28)
    constexpr std::size_t kImageWidth = 28;
    constexpr std::size_t kImageHeight = 28;
    constexpr std::size_t kImageSize = kImageWidth * kImageHeight;

    /// @brief Size and stride of the max pooling done after each convolution (MaxPool2d(2, 2))
    constexpr std::size_t kPoolSize = 2;

    /// @brief Padding of each convolution, not stored in the model file (see utils/CNN.py)
    constexpr std::size_t kConvPadding[] = {2, 0};
    constexpr std::size_t kConvCount = sizeof(kConvPadding) / sizeof(kConvPadding[0]);

    /// @brief Number of output classes (digits 0-9)
    constexpr std::size_t kClassCount = 10;

    /// @brief Feature maps, indexed [channel][row][column]
    using Image3D = std::vector<std::vector<std::vector<float>>>;

    /// @brief Types of available neural network models
    enum ModelType
    {
        MLP,
        CNN,
        UNKNOWN, // In case none are available
    };

    struct Normalization
    {
        std::size_t channels = 0;
        float avg = 0.f;
        float stdVariation = 1.f;
    };
    /// @brief ReLU activation, applied in place
    struct ReLu
    {
        static void apply(std::vector<float> &x)
        {
            for (float &v : x)
                v = std::max(v, 0.0f);
        }

        static void apply(Image3D &x)
        {
            for (auto &channel : x)
                for (auto &row : channel)
                    apply(row);
        }
    };

    struct DenseLayer
    {
        std::size_t in, out;
        std::vector<float> weight, bias;
    };

    /// @brief 2D convolution with stride 1 (cross-correlation, like PyTorch)
    /// weight shape = [outC][inC][kernel][kernel] (PyTorch order)
    struct Conv2d
    {
        std::size_t inC = 0, outC = 0, kernel = 0, pad = 0;
        std::vector<float> weight, bias;

        Image3D forward(const Image3D &input) const;
    };

    /// @brief Singleton class representing a Neural Network for inference
    class NeuralNetwork
    {

    public:
        /// @brief Get the singleton instance of the Neural Network
        /// @return Reference to the Neural Network instance
        static NeuralNetwork &getInstance()
        {
            static NeuralNetwork instance;
            return instance;
        }

        /// @brief Deleted copy constructor to prevent cloning the singleton
        NeuralNetwork(const NeuralNetwork &) = delete;

        /// @brief Deleted assignment operator to prevent assigning the singleton
        NeuralNetwork &operator=(const NeuralNetwork &) = delete;

        /// @brief Destructor
        ~NeuralNetwork() = default;

        /// @brief Determine the model type (CNN or MLP) from its path
        /// @param modelPath Path to the model file
        /// @return True is modelType set, false otherwise
        bool getModelType(const std::string &modelPath);

        /// @brief Read and load the model weights into memory
        /// @param modelPath Path to the model weights file
        /// @return True if weights were loaded successfully, false otherwise
        bool readLoadModelWeight(const std::string &modelPath);

        /// @brief
        std::vector<float> forwardPropagation(const std::vector<float> &image);

        /// @brief Predict the digit from image
        /// @param image 784 pixel values 28x28
        /// @return The predicted digit (0-9), or -1 on error
        int predict(const std::vector<float> &image);

        /// @brief Print the loaded model data (type, normalization, layers, weight statistics)
        void printModelInfo() const;

        /// @brief Search for text inside another text
        /// @param baseTxt : Text to search in
        /// @param searchTxt : Text to search
        /// @return Return npos if not found, another size otherwise
        size_t findCaseInsensitive(const std::string &baseTxt, const std::string &searchTxt);

    private:
        /// @brief Default constructor, private so only getInstance() can create the instance
        NeuralNetwork() = default;

        /// @brief Check that the loaded layers are consistent (sizes, biases, model type)
        bool checkModel() const;

        /// @brief Max pooling (MaxPool2d(2))
        static Image3D maxPool(const Image3D &input);

        /// @brief Put the feature maps in a flat vector (channel, row, column order)
        static std::vector<float> flatten(const Image3D &input);

        /// @brief Fully connected layer
        static std::vector<float> dense(const DenseLayer &layer, const std::vector<float> &x);

        ModelType E_modelType = ModelType::UNKNOWN;
        Normalization norm;
        std::vector<DenseLayer> denseLayers;
        std::vector<Conv2d> convLayers;
    };

} // namespace Inference

#endif // NEURAL_NETWORK_H
