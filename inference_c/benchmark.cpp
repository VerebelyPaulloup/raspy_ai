// Cette partie pour le benchmark a été fait avec Claude code car il ne s'agit que du benchmark

// Benchmark of the C++ inference on the MNIST test set, without camera or OpenCV.
//
// Usage: ./benchmark <model.txt> [images-idx3-ubyte] [labels-idx1-ubyte] [predictions.csv]
//
// Prints the accuracy and the time of one forward pass (mean, median, p95, min).
// The CSV (index,label,pred,logit0..logit9) is read by utils/benchmark.py to check
// that PyTorch and C++ give the same predictions.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "neural_network.hpp"

namespace
{
    std::uint32_t readBigEndian(std::ifstream &f)
    {
        unsigned char b[4] = {};
        f.read(reinterpret_cast<char *>(b), 4);
        return (std::uint32_t(b[0]) << 24) | (std::uint32_t(b[1]) << 16) | (std::uint32_t(b[2]) << 8) | b[3];
    }

    /// @brief Read an IDX file (MNIST format): magic, dimensions, then raw bytes
    bool readIdx(const std::string &path, std::uint32_t expectedMagic, std::vector<std::uint32_t> &dims,
                 std::vector<unsigned char> &data)
    {
        std::ifstream f(path, std::ios::binary);
        if (!f)
        {
            std::cerr << "Can't open " << path << '\n';
            return false;
        }
        if (readBigEndian(f) != expectedMagic)
        {
            std::cerr << "Bad IDX magic number in " << path << '\n';
            return false;
        }
        const std::size_t nDims = expectedMagic & 0xFF;
        std::size_t total = 1;
        dims.clear();
        for (std::size_t i = 0; i < nDims; ++i)
        {
            dims.push_back(readBigEndian(f));
            total *= dims.back();
        }
        data.resize(total);
        f.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(total));
        return static_cast<std::size_t>(f.gcount()) == total;
    }
} // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "Usage: " << argv[0]
                  << " <model.txt> [images-idx3-ubyte] [labels-idx1-ubyte] [predictions.csv]\n";
        return 1;
    }
    const std::string modelPath = argv[1];
    const std::string imagesPath = argc > 2 ? argv[2] : "../datasets/MNIST/raw/t10k-images-idx3-ubyte";
    const std::string labelsPath = argc > 3 ? argv[3] : "../datasets/MNIST/raw/t10k-labels-idx1-ubyte";
    const std::string csvPath = argc > 4 ? argv[4] : "";

    Inference::NeuralNetwork &nn = Inference::NeuralNetwork::getInstance();
    if (!nn.getModelType(modelPath) || !nn.readLoadModelWeight(modelPath))
    {
        std::cerr << "Can't load model: " << modelPath << '\n';
        return 1;
    }

    std::vector<std::uint32_t> imgDims, lblDims;
    std::vector<unsigned char> pixels, labels;
    if (!readIdx(imagesPath, 0x00000803, imgDims, pixels) || !readIdx(labelsPath, 0x00000801, lblDims, labels))
        return 1;
    const std::size_t count = imgDims[0];
    if (imgDims[1] * imgDims[2] != Inference::kImageSize || lblDims[0] != count)
    {
        std::cerr << "Unexpected image size or label count\n";
        return 1;
    }

    std::vector<std::vector<float>> images(count, std::vector<float>(Inference::kImageSize));
    for (std::size_t n = 0; n < count; ++n)
        for (std::size_t i = 0; i < Inference::kImageSize; ++i)
            images[n][i] = pixels[n * Inference::kImageSize + i];

    // Warm-up: caches and CPU frequency
    for (std::size_t n = 0; n < std::min<std::size_t>(200, count); ++n)
        nn.forwardPropagation(images[n]);

    std::vector<double> timesUs(count);
    std::vector<std::vector<float>> allLogits(count);
    std::size_t correct = 0;
    for (std::size_t n = 0; n < count; ++n)
    {
        const auto t0 = std::chrono::steady_clock::now();
        allLogits[n] = nn.forwardPropagation(images[n]);
        const auto t1 = std::chrono::steady_clock::now();
        timesUs[n] = std::chrono::duration<double, std::micro>(t1 - t0).count();

        const auto &l = allLogits[n];
        const int pred = static_cast<int>(std::distance(l.begin(), std::max_element(l.begin(), l.end())));
        correct += pred == labels[n];
    }

    std::vector<double> sorted = timesUs;
    std::sort(sorted.begin(), sorted.end());
    const double mean = std::accumulate(sorted.begin(), sorted.end(), 0.0) / count;

    std::printf("model      : %s\n", modelPath.c_str());
    std::printf("images     : %zu\n", count);
    std::printf("accuracy   : %.2f %% (%zu/%zu)\n", 100.0 * correct / count, correct, count);
    std::printf("time (us)  : mean %.2f | median %.2f | p95 %.2f | min %.2f\n", mean, sorted[count / 2],
                sorted[count * 95 / 100], sorted.front());

    if (!csvPath.empty())
    {
        std::ofstream csv(csvPath);
        csv << "index,label,pred";
        for (std::size_t k = 0; k < Inference::kClassCount; ++k)
            csv << ",logit" << k;
        csv << '\n';
        char buf[32];
        for (std::size_t n = 0; n < count; ++n)
        {
            const auto &l = allLogits[n];
            const int pred = static_cast<int>(std::distance(l.begin(), std::max_element(l.begin(), l.end())));
            csv << n << ',' << int(labels[n]) << ',' << pred;
            for (float v : l)
            {
                std::snprintf(buf, sizeof(buf), ",%.9g", v);
                csv << buf;
            }
            csv << '\n';
        }
        std::printf("predictions: %s\n", csvPath.c_str());
    }
    return 0;
}
