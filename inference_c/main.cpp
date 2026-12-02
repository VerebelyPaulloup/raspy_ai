#include <opencv2/opencv.hpp>
#include <iostream>
#include <csignal>
#include <atomic>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include "neural_network.hpp"

#ifndef MODEL_PATH
#define MODEL_PATH "../models/CNN_augmented_20261123_110212/best_epoch.txt"
#endif

constexpr int kPhotoSize = 64;
constexpr unsigned char kSeuil = 128;

std::atomic<bool> running(true);
void sigHandler(int) { running = false; }

static std::vector<float> preprocess(const cv::Mat &roi)
{
    cv::Mat gray, bg, grayF, bgF, flat;
    cv::cvtColor(roi, gray, cv::COLOR_BGR2GRAY);
    const int k = (std::max(std::min(gray.rows, gray.cols), 31) / 2) | 1;
    cv::GaussianBlur(gray, bg, cv::Size(k, k), 0);
    gray.convertTo(grayF, CV_32F);
    bg.convertTo(bgF, CV_32F, 1.0, 1.0);
    cv::divide(grayF, bgF, flat, 200.0);
    flat.convertTo(flat, CV_8U);
    cv::GaussianBlur(flat, flat, cv::Size(3, 3), 0);

    cv::Mat mask;
    cv::threshold(flat, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    if (cv::mean(mask)[0] > 127)
        cv::bitwise_not(mask, mask);

    cv::Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(mask, labels, stats, centroids);
    cv::Mat clean = cv::Mat::zeros(mask.size(), CV_8U);
    const double minArea = 0.004 * mask.total();
    for (int i = 1; i < n; ++i)
    {
        const int x = stats.at<int>(i, cv::CC_STAT_LEFT);
        const int y = stats.at<int>(i, cv::CC_STAT_TOP);
        const int w = stats.at<int>(i, cv::CC_STAT_WIDTH);
        const int h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        const int area = stats.at<int>(i, cv::CC_STAT_AREA);
        const bool touches = x == 0 || y == 0 || x + w >= mask.cols || y + h >= mask.rows;
        if (area >= minArea && !touches)
            clean.setTo(255, labels == i);
    }
    if (cv::countNonZero(clean) == 0)
        return {};

    cv::Mat digit = clean(cv::boundingRect(clean)).clone();
    const int side = std::max(digit.rows, digit.cols);
    if (side < 0.25 * std::min(mask.rows, mask.cols))
        return {};

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(digit.clone(), contours, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);
    double perim = 0.0;
    for (const auto &c : contours)
        perim += cv::arcLength(c, true);
    const double stroke = 2.0 * cv::countNonZero(digit) / std::max(perim, 1.0);
    const int extra = cvRound(0.11 * side - stroke);
    if (extra >= 1)
    {
        const int e = std::min(extra, 12) | 1;
        cv::dilate(digit, digit, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(e, e)));
    }

    const double scale = 20.0 / side;
    cv::resize(digit, digit,
               cv::Size(std::max(1, cvRound(digit.cols * scale)),
                        std::max(1, cvRound(digit.rows * scale))),
               0, 0, cv::INTER_AREA);
    cv::Mat canvas = cv::Mat::zeros(Inference::kImageHeight, Inference::kImageWidth, CV_8U);
    digit.copyTo(canvas(cv::Rect((canvas.cols - digit.cols) / 2,
                                 (canvas.rows - digit.rows) / 2,
                                 digit.cols, digit.rows)));

    const cv::Moments m = cv::moments(canvas);
    if (m.m00 > 0)
    {
        const cv::Matx23f shift(1, 0, static_cast<float>(14 - m.m10 / m.m00),
                                0, 1, static_cast<float>(14 - m.m01 / m.m00));
        cv::warpAffine(canvas, canvas, shift, canvas.size());
    }
    cv::GaussianBlur(canvas, canvas, cv::Size(3, 3), 0);

    return std::vector<float>(canvas.begin<uchar>(), canvas.end<uchar>());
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
        "openh264enc bitrate=4000000 gop-size=15 ! "
        "h264parse config-interval=1 ! "
        "mpegtsmux ! tcpserversink host=0.0.0.0 port=8554",
        cv::CAP_GSTREAMER, 0, 30, cv::Size(1280, 720), true);
    if (!writer.isOpened())
    {
        std::cerr << "Erreur: output\n";
        return 1;
    }

    // Local window only if a screen is available
    const bool showLocal = std::getenv("DISPLAY") || std::getenv("WAYLAND_DISPLAY");
    const std::string windowName = "RPi Cam";
    if (showLocal)
        cv::namedWindow(windowName, cv::WINDOW_NORMAL);
    else
        std::cout << "No screen: TCP stream only (port 8554)\n";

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

        if (showLocal)
        {
            cv::imshow(windowName, frame);
            // waitKey refreshes the window; 'q' or Esc quits
            const int key = cv::waitKey(1) & 0xFF;
            if (key == 'q' || key == 27)
                running = false;
        }
    }
    if (showLocal)
        cv::destroyAllWindows();
    return 0;
}