#include <opencv2/opencv.hpp>
#include <iostream>
#include <csignal>
#include <atomic>
#include <cstdio>
#include "neural_network.hpp"

extern "C"
{
#include "Bmp2Matrix.h"
#include "TraitementImage.h"
    void MasqueBitmap(BMP *pBitmap, unsigned char val); // définie dans TraitementImage.c mais absente du .h
}

#ifndef MODEL_PATH
#define MODEL_PATH "../models/CNN_augmented_20261123_110212/best_epoch.txt"
#endif

constexpr int kPhotoSize = 64;        // comme tailleLargeurPhoto dans Traitement/main.c
constexpr unsigned char kSeuil = 128; // 230 dans Traitement/main.c, à ajuster selon la lumière

std::atomic<bool> running(true);
void sigHandler(int) { running = false; }

/// @brief ROI caméra -> BMP -> RognerBitmapMax + MasqueBitmap -> 28x28
/// @return 784 pixels, vide si aucun chiffre
static std::vector<float> preprocess(const cv::Mat &roi)
{
    cv::Mat small;
    cv::resize(roi, small, cv::Size(kPhotoSize, kPhotoSize), 0, 0, cv::INTER_AREA);

    BMP bmp{};
    bmp.infoHeader.largeur = kPhotoSize;
    bmp.infoHeader.hauteur = kPhotoSize;
    AllouerBMP(&bmp);

    for (int i = 0; i < kPhotoSize; ++i)
        for (int j = 0; j < kPhotoSize; ++j)
        {
            cv::Vec3b p = small.at<cv::Vec3b>(i, j);
            bmp.mPixels[i][j].bleu = 255 - p[0];
            bmp.mPixels[i][j].vert = 255 - p[1];
            bmp.mPixels[i][j].rouge = 255 - p[2];
        }

    ConvertRGB2Gray(&bmp);
    RognerBitmapMax(&bmp, kSeuil);
    MasqueBitmap(&bmp, kSeuil);

    std::vector<float> image;
    int h = bmp.infoHeader.hauteur, w = bmp.infoHeader.largeur;
    if (h > 0 && w > 0)
    {
        cv::Mat gray(h, w, CV_8UC1);
        for (int i = 0; i < h; ++i)
            for (int j = 0; j < w; ++j)
                gray.at<uchar>(i, j) = bmp.mPixelsGray[i][j];

        cv::Mat digit;
        cv::resize(gray, digit, cv::Size(Inference::kImageWidth, Inference::kImageHeight));
        if (cv::countNonZero(digit) > 0)
            image.assign(digit.begin<uchar>(), digit.end<uchar>());
    }

    DesallouerBMP(&bmp);
    return image;
}

int main(int argc, char **argv)
{
    signal(SIGINT, sigHandler);
    signal(SIGTERM, sigHandler);

    std::string modelPath = argc > 1 ? argv[1] : MODEL_PATH;

    Inference::NeuralNetwork &nn = Inference::NeuralNetwork::getInstance();
    if (!nn.getModelType(modelPath) || !nn.readLoadModelWeight(modelPath))
    {
        std::cerr << "Can't load model: " << modelPath << '\n';
        return -1;
    }

    cv::VideoCapture cap(
        "tcpclientsrc host=127.0.0.1 port=5000 ! h264parse ! avdec_h264 ! videoconvert ! "
        "video/x-raw,format=BGR ! appsink drop=1 sync=0",
        cv::CAP_GSTREAMER);
    if (!cap.isOpened())
    {
        std::cerr << "Erreur: input\n";
        return 1;
    }

    cv::VideoWriter writer(
        "appsrc ! videoconvert ! video/x-raw,format=I420 ! "
        "x264enc tune=zerolatency speed-preset=ultrafast bitrate=4000 key-int-max=15 ! "
        "video/x-h264,profile=baseline ! h264parse config-interval=1 ! "
        "mpegtsmux ! tcpserversink host=0.0.0.0 port=8554",
        cv::CAP_GSTREAMER, 0, 30, cv::Size(1280, 720), true);
    if (!writer.isOpened())
    {
        std::cerr << "Erreur: output\n";
        return 1;
    }

    cv::Rect roi(460, 180, 360, 360);
    cv::Mat frame;

    while (running && cap.read(frame))
    {
        if (frame.empty())
            continue;

        std::vector<float> image = preprocess(frame(roi));
        int digit = image.empty() ? -1 : nn.predict(image);

        std::string label = digit >= 0 ? "Chiffre: " + std::to_string(digit) : "Aucun chiffre";
        std::cout << label << std::endl;

        cv::rectangle(frame, roi, cv::Scalar(0, 255, 0), 3);
        cv::putText(frame, label, cv::Point(roi.x, roi.y - 15),
                    cv::FONT_HERSHEY_SIMPLEX, 1.5, cv::Scalar(0, 255, 0), 3);
        writer.write(frame);
    }

    return 0;
}