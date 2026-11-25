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

    struct DenseLayer
    {
        std::size_t in, out;
        std::vector<float> weight, bias;
    };

    /// @brief Convolution layer, weight shape = [outC][inC][kernel][kernel] (PyTorch order)
    struct ConvLayer
    {
        std::size_t inC, outC, kernel, stride, pad;
        std::vector<float> weight, bias;
    };

    /// @brief Size of a feature map (channels x height x width)
    struct Shape
    {
        std::size_t c, h, w;
        std::size_t size() const { return c * h * w; }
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

        /// @brief Shape of the data after all conv + pool layers (input of the first dense layer)
        Shape convOutputShape() const;

        /// @brief Convolution + ReLU, then max pooling
        static std::vector<float> convReluPool(const ConvLayer &layer, const std::vector<float> &x, Shape &shape);

        /// @brief Fully connected layer, with ReLU if requested
        static std::vector<float> dense(const DenseLayer &layer, const std::vector<float> &x, bool relu);

        ModelType E_modelType = ModelType::UNKNOWN;
        Normalization norm;
        std::vector<DenseLayer> denseLayers;
        std::vector<ConvLayer> convLayers;
    };

} // namespace Inference

#endif // NEURAL_NETWORK_H