#include <opencv2/opencv.hpp>
#include <iostream>

// Include dlib header files
#include <dlib/image_processing.h>
#include <dlib/image_io.h>

int main() {
    // Open the default camera (usually device 0)
    cv::VideoCapture cap(0);

    // Check if the camera opened successfully
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open webcam." << std::endl;
        return -1;
    }

    cv::Mat frame;
    std::cout << "Press 'q' to quit the video feed." << std::endl;

    while (true) {
        cap >> frame; // Capture a new frame

        if (frame.empty()) {
            std::cerr << "Error: Captured empty frame." << std::endl;
            break;
        }

        cv::imshow("Webcam Feed", frame); // Show the frame

        // Exit on 'q' key press
        if (cv::waitKey(1) == 'q') {
            break;
        }
    }

    cap.release();              // Release the camera
    cv::destroyAllWindows();    // Close all OpenCV windows
    return 0;
}
